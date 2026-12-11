"""
agent.py — Forge Agent (P3 implementation: 8-step pipeline)

Based on Google ADK LoopAgent design, but without google-adk SDK dependency:
  1. LoopAgent: iterates in order sense -> experience -> diagnose -> plan -> train
                 -> evaluate -> decide -> learn -> notify
  2. Session State: shared whiteboard for cross-agent data passing
  3. Tool/Skill: standalone modules with preconditions (PRD §3.3 contract pattern)
  4. Degraded mode: degrade when LLM unreachable, silent when Feishu unconfigured (PRD C1, H6)

Scope:
  - Framework + state.py + timer
  - 6-probe interface signatures (only gpu.py actually calls nvidia-smi)
  - think / skills / gates placeholders
  - All paths wrapped in try/except

Fault-tolerance iron rules:
  1. Experience/storage crash -> must not bring down the whole loop
  2. Resource saturation -> must actively early-exit (Forge equivalent: GPU/VRAM)
  3. Must have act closure (not just alarm)
  4. All I/O try/except, failure fallback
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, Tuple

from forge.core.session_state import SessionState
from forge.core.persistent_state import PersistentState
from forge.core import notify as notify_module

from forge.think.diagnose import diagnose, degrade
from forge.think import diagnose_llm as diagnose_llm_mod
diagnose_llm = diagnose_llm_mod.diagnose
from forge.think.experience import search_experience
from forge.think.plan import plan_training, plan_collection
from forge.think.decide import decide_next
from forge.think.evaluate import evaluate_checkpoint
from forge.think.learn import record_experience

from forge.skills import train as train_skill
from forge.skills import evaluate as evaluate_skill
from forge.skills import rollback as rollback_skill
from forge.skills import deploy as deploy_skill
from forge.skills import collect as collect_skill

# gates - P4: wired into run_loop
from forge.gates import (
    check_vram,
    check_data_volume,
    check_conflict,
    check_failure_rate,
)
from forge.gates.deploy import check as check_deploy

# senses — P0 only gpu wired, others placeholder
from forge.senses.gpu import run_all as run_gpu_probe
from forge.senses.data import run_all as run_data_probe
from forge.senses.model import run_all as run_model_probe
from forge.senses.training import run_all as run_training_probe
from forge.senses.external import run_all as run_external_probe
from forge.senses.goal import run_all as run_goal_probe

logger = logging.getLogger("forge.agent")



# ── Config loading ──────────────
DEFAULT_AGENT_YAML = os.path.expanduser("~/.forge/config/agent.yaml")


class ConfigLoader:
    """Load config from agent.yaml, returns empty dict on failure (fail-open)."""

    def __init__(self, path: str = None):
        """Load config from the given path (defaults to DEFAULT_AGENT_YAML)."""
        self.path = path or DEFAULT_AGENT_YAML
        self.data = self._load()

    def _load(self) -> dict:
        """Load YAML config; returns {} if file missing or unparseable."""
        if not os.path.isfile(self.path):
            logger.warning(f"agent.yaml not found: {self.path}, using defaults")
            return {}
        try:
            import yaml
            with open(self.path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"agent.yaml load failed: {e}, using defaults")
            return {}

    def get(self, dotted_key: str, default=None):
        """Get value by dotted path, e.g. 'loop.interval_seconds'."""
        keys = dotted_key.split(".")
        v = self.data
        for k in keys:
            if isinstance(v, dict) and k in v:
                v = v[k]
            else:
                return default
        return v


class ForgeAgent:
    """Forge main Agent (P3: 8-step pipeline, no LLM calls or training inside the class)."""

    def __init__(self,
                 state_path: str = None,
                 health_report_path: str = None,
                 config_path: str = None):
        """Initialize agent with config, session, and persistent state."""
        self.config = ConfigLoader(config_path)
        self.session = SessionState()
        self.persistent = PersistentState(state_path)

        self.health_report_path = health_report_path or os.path.expanduser(
            "~/.forge/team_health.json"
        )

        # Lesson: corrupted state must not bring down the whole agent
        try:
            self.persistent.load()
        except Exception as e:
            logger.warning(f"persistent.load() failed: {e} — using defaults")

    # ── Pre-flight ─────────────────────────────

    def check_preconditions(self) -> Tuple[bool, str]:
        """Pre-flight check before loop execution.

        Three checks:
          1. config directory exists
          2. state directory writable
          3. disk >= 1GB
        """
        try:
            config_dir = os.path.expanduser("~/.forge/config")
            if not os.path.isdir(config_dir):
                return False, f"config directory missing: {config_dir}"

            state_dir = os.path.dirname(self.persistent.path) or "."
            test_file = os.path.join(state_dir, ".forge_write_test")
            try:
                with open(test_file, "w") as f:
                    f.write("ok")
                os.remove(test_file)
            except Exception as e:
                return False, f"state directory not writable ({state_dir}): {e}"

            # Disk free space
            import shutil
            total, used, free = shutil.disk_usage(state_dir)
            free_gb = free / (1024 ** 3)
            if free_gb < 1.0:
                return False, f"insufficient disk: {free_gb:.1f}GB (< 1GB)"

            return True, "ok"
        except Exception as e:
            # Lesson: the check itself failing must not crash
            return False, f"precondition check exception: {e}"

    # ── 6 probes ─────────────────────────────────────────

    def sense(self) -> dict:
        """Phase 1: collect training ecosystem status (P0: GPU real + 5 probe placeholders).

        Each probe wrapped in try/except; single probe failure must not bring down the whole.
        """
        status = {"ts": datetime.utcnow().isoformat() + "Z"}

        probes = [
            ("gpu",      run_gpu_probe),
            ("data",     run_data_probe),
            ("model",    run_model_probe),
            ("training", run_training_probe),
            ("external", run_external_probe),
            ("goal",     run_goal_probe),
        ]

        for name, runner in probes:
            try:
                status[name] = runner()
            except Exception as e:
                logger.warning(f"sense.{name} failed: {e}")
                status[name] = {"available": False, "error": str(e)}

        self.session.set("status", status)

        # Flapping detection (C3): record GPU available state
        gpu_ok = "ok" if status.get("gpu", {}).get("available") else "down"
        try:
            self.persistent.record_state("gpu", gpu_ok)
        except Exception as e:
            logger.warning(f"record_state failed: {e}")

        gpu = status.get("gpu", {})
        logger.info(
            f"sense: GPU {gpu_ok} | "
            f"VRAM={gpu.get('vram_used_gb', '?')}/{gpu.get('vram_total_gb', '?')}GB "
            f"({gpu.get('vram_avail_gb', '?')}GB free) | "
            f"temp={gpu.get('temp_c', '?')}°C"
        )
        return status

    # ── Action audit helper ────────────────────────────

    def _record_action(self, action: str, result: Dict[str, Any]) -> None:
        """Append an action entry to session.actions (audit trail)."""
        try:
            actions = list(self.session.get("actions") or [])
            actions.append({"action": action, "result": result, "ts": time.time()})
            self.session.set("actions", actions)
        except Exception as e:
            logger.warning(f"_record_action failed: {e}")

    # ── P3 8-step pipeline (sub-methods) ─────────────────────

    def _step_experience(self) -> None:
        """Step 1: experience retrieval.

        Contract:
          - call think.experience.search_experience(summary, status)
          - write to session.experience
          - any exception -> log warning + session.experience = []
        """
        try:
            summary = self.session.status_summary
            json_status = self.session.get("status", {})
            experiences = search_experience(summary, json_status)
            self.session.set("experience", experiences)
        except Exception as e:
            logger.warning(f"experience phase failed: {e}")
            self.session.set("experience", [])
            self.session.set("degraded", True)

    def _step_diagnose(self) -> None:
        """Step 2: diagnosis (C1 degrade fallback).

        Contract:
          - call think.diagnose.diagnose(session) — degrade to degrade() when LLM unreachable
          - write to session.diagnosis
          - diagnosis_source == 'degrade' -> session.degraded = True, llm_unreachable = True
          - exception -> write error diagnosis fallback
        """
        # Prefer minimax API, fallback Ollama, finally degrade
        try:
            # 1) Prefer minimax API
            status = self.session.get("status", {}) or {}
            history = (self.persistent.data.get("training_history") or [])[-3:]
            diagnose_result = diagnose_llm(status, history)
            if diagnose_result.get("diagnosis_source") == "llm":
                diagnosis = diagnose_result
                diagnosis["source"] = "minimax"
                # Normalize action -> suggested_action.
                # Original bug: diagnose_llm returns {"action": "train", ...} but downstream
                # train_agent/plan all read from suggested_action -> without normalization
                # always falls to wait, LLM decision bypassed.
                if "suggested_action" not in diagnosis and "action" in diagnosis:
                    diagnosis["suggested_action"] = diagnosis["action"]
                logger.info(f"diagnose: action={diagnosis.get('action')} suggested_action={diagnosis.get('suggested_action')} escalate={diagnosis.get('escalate')}")
            else:
                # 2) Fallback Ollama (local qwen3:8b)
                diagnosis = diagnose(self.session)
                if diagnosis.get("diagnosis_source") == "degrade":
                    self.session.set("llm_unreachable", True)
                    self.session.set("degraded", True)
            self.session.set("diagnosis", diagnosis)
        except Exception as e:
            logger.warning(f"diagnose failed: {e}")
            self.session.set("diagnosis", {
                "overall_status": "unknown",
                "diagnosis_source": "error",
                "findings": [],
                "escalate": False,
                "suggested_action": "wait",
            })

    # ── Data collection trigger ──
    def _should_trigger_collect(self) -> Tuple[bool, str]:
        """Determine whether collect should be triggered (with freshness comparison):
          - status.data.available is False, or
          - status.data.new_count < data_min_new (from goal), or
          - status.data.newest_created_at older than stale_after_hours (default 24h)
            (covers stale-hash residue after goal.yaml / source adjustment)
        Returns (should_collect, reason)
        """
        try:
            from datetime import datetime, timezone
            status = self.session.get("status", {})
            data = (status or {}).get("data", {}) or {}
            goal = (status or {}).get("goal", {}) or {}
            training = goal.get("training", {}) if isinstance(goal, dict) else {}
            # data_min_new defaults to 100 (original default 0 caused no data-volume check)
            data_min_new = int(training.get("data_min_new", 100) or 100)
            stale_after_hours = int(training.get("stale_after_hours", 24) or 24)

            if not data.get("available", False):
                return True, "data not available"
            # Prefer total_count (total), fallback new_count (24h new)
            total_count = int(data.get("total_count", 0) or 0)
            new_count = int(data.get("new_count", 0) or 0)
            effective_count = total_count if total_count > 0 else new_count
            if effective_count < data_min_new:
                return True, f"data {effective_count} < data_min_new {data_min_new}"

            # Freshness check
            newest = data.get("newest_created_at")
            if newest:
                try:
                    # ISO 8601: "2026-07-17T12:40:00"
                    last_dt = datetime.fromisoformat(newest)
                    # If naive datetime, assume UTC
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=timezone.utc)
                    now = datetime.now(timezone.utc)
                    age_hours = (now - last_dt).total_seconds() / 3600
                    if age_hours > stale_after_hours:
                        return True, f"newest_created_at age {age_hours:.1f}h > stale_after_hours {stale_after_hours}h"
                except Exception as e:
                    logger.warning(f"freshness check parse failed for {newest!r}: {e}")

            return False, "data sufficient"
        except Exception as e:
            logger.warning(f"_should_trigger_collect failed: {e}")
            return False, f"check exception: {e}"

    def _step_plan_collection(self) -> None:
        """Phase 1: generate data collection plan when _should_trigger_collect is True.
        Writes to session.collect_plan.

        P1: collect-first order — CollectAgent runs before TrainAgent, so diagnosis /
        experience are empty here (by design). diagnose runs inside TrainAgent, seeing
        fresh data after collect, which is more reasonable.
        """
        try:
            should, reason = self._should_trigger_collect()
            if not should:
                self.session.set("collect_plan", {"feasible": False, "skipped": reason})
                return

            status = self.session.get("status", {})
            goal = (status or {}).get("goal", {}) or {}
            diagnosis = self.session.get("diagnosis", {})
            experience = self.session.get("experience", [])

            plan = plan_collection(status, goal, diagnosis, experience)
            self.session.set("collect_plan", plan)
            logger.info(f"collect plan: feasible={plan.get('feasible')}, "
                        f"sources={plan.get('sources_to_use')}, "
                        f"reason={plan.get('block_reason')}")
        except Exception as e:
            logger.warning(f"_step_plan_collection failed: {e}")
            self.session.set("collect_plan", {
                "feasible": False,
                "block_reason": f"step exception: {e}",
                "warnings": [str(e)],
            })

    def _step_collect(self) -> None:
        """Phase 1: execute collect skill, then re-sense data.

        Fault tolerance: collect failure must not bring down the loop, degrade to wait.
        """
        try:
            collect_plan = self.session.get("collect_plan", {})
            if not collect_plan.get("feasible", False):
                logger.info(f"collect skipped: {collect_plan.get('block_reason') or collect_plan.get('skipped')}")
                self._record_action("collect", {
                    "ok": False,
                    "skipped": collect_plan.get("block_reason") or collect_plan.get("skipped"),
                })
                return

            goal_yaml_path = collect_plan.get("goal_yaml_path")
            if not goal_yaml_path:
                self._record_action("collect", {"ok": False, "skipped": "no goal_yaml_path"})
                return

            logger.info(f"collect start: {goal_yaml_path}")
            result = collect_skill.execute(goal_yaml_path, state=self.session)
            self._record_action("collect", result)
            logger.info(f"collect done: ok={result.get('ok')}, "
                        f"indexed={result.get('indexed_count')}, "
                        f"duration={result.get('duration_seconds', 0):.1f}s")

            # Re-sense data after collect completes
            if result.get("ok"):
                try:
                    fresh_data = run_data_probe()
                    status = self.session.get("status", {})
                    if isinstance(status, dict):
                        status["data"] = fresh_data
                        self.session.set("status", status)
                except Exception as e:
                    logger.warning(f"re-sense data after collect failed: {e}")
        except Exception as e:
            logger.warning(f"_step_collect failed: {e}")
            self._record_action("collect", {"ok": False, "error": str(e)})

    def _step_plan(self) -> None:
        """Step 3: training plan + integrate collect trigger.

        Contract:
          - call think.plan.plan_training(status, goal, diagnosis, experience)
          - write to session.plan
          - only generate when diagnosis.suggested_action == 'train' or 'retrain'
          - exception -> write infeasible plan fallback
        """
        try:
            status = self.session.get("status", {})
            goal = status.get("goal", {}) if isinstance(status, dict) else {}
            diagnosis = self.session.get("diagnosis", {})
            experience = self.session.get("experience", [])

            action = diagnosis.get("suggested_action", "wait")
            if action not in ("train", "retrain"):
                # Not training, skip plan. Carry skip_reason so _step_train's skipped
                # action carries diagnosis reason, audit trail observable.
                self.session.set("plan", {
                    "feasible": False,
                    "skip": True,
                    "skip_reason": f"diagnosis={action}",
                })
                return

            plan = plan_training(status, goal, diagnosis, experience)
            self.session.set("plan", plan)
        except Exception as e:
            logger.warning(f"plan failed: {e}")
            self.session.set("plan", {
                "feasible": False,
                "block_reason": f"plan exception: {e}",
               "warnings": [str(e)],
           })

    def _run_training_gates(self, plan, status):
        """P4: pass 4 gates before training.

        Each gate independently try/except; gate itself crashing -> fail-CLOSED.
        This is a critical audit fix — any gate itself raising must not bypass training
        (especially conflict gate detects concurrent training; letting exceptions through
        would cause double-write checkpoint).

        Returns: (True, "ok") or (False, "blocked_reason")
        """
        gate_calls = [
            ("VRAM", lambda: check_vram(plan, status)),
            ("Data", lambda: check_data_volume(status.get("data", {}))),
            ("Conflict", lambda: check_conflict(status)),
            ("Failure", lambda: check_failure_rate(self.persistent.data)),
        ]
        for name, call in gate_calls:
            try:
                ok, reason = call()
            except Exception as e:
                # Gate itself crashed -> fail-CLOSED (training blocked, safety > progress)
                logger.error(f"{name} gate crashed: {type(e).__name__}: {e}")
                return False, f"{name} gate: gate_error: {type(e).__name__}: {e}"
            if not ok:
                return False, f"{name} gate: " + reason
        return True, "all_gates_passed"

    def _step_train(self) -> None:
        """Step 4: training execution.

        Contract:
          - call skills.train.execute(plan, state) — real training / degrade returns ok=False
          - write to session.actions audit
          - when ok=False do not write checkpoint directory
          - exception -> log + record action
        """
        try:
            plan = self.session.get("plan", {})
            state = {
                "status": self.session.get("status", {}),
                "diagnosis": self.session.get("diagnosis", {}),
            }
            if not plan.get("feasible", False):
                # Prefer passing through plan's skip_reason / block_reason,
                # so train:skipped audit action carries specific reason
                # (diagnosis=... / gpu_unavailable / insufficient_data / ...).
                skip_reason = (
                    plan.get("skip_reason")
                    or plan.get("block_reason")
                    or "plan not feasible"
                )
                self._record_action("train", {"ok": False, "skipped": skip_reason})
                return

            # P4 gate check: 4 gates before training
            status = self.session.get("status", {})
            gates_ok, gate_reason = self._run_training_gates(plan, status)
            if not gates_ok:
                logger.warning("training blocked by gate: %s", gate_reason)
                self._record_action("train", {"ok": False, "skipped": "gate: " + gate_reason})
                return

            result = train_skill.execute(plan, state)
            self._record_action("train", result)
            if not result.get("ok", False):
                logger.info(f"train skill returned ok=False: {result.get('error') or result.get('skipped')}")
        except Exception as e:
            logger.warning(f"train step failed: {e}")
            self._record_action("train", {"ok": False, "error": str(e)})

    def _step_evaluate(self) -> None:
        """Step 5: evaluation.

        Contract:
          - call evaluate_skill.execute(checkpoint_dict, session_state, level="auto")
            checkpoint_dict = {"path": ckpt_path, "run_id": ..., "metrics": ...}
          - take checkpoint_path from last train action.result
          - write to session.actions audit
          - exception -> log + skip
        """
        try:
            # Take last train's checkpoint info
            train_result: Dict[str, Any] = {}
            for act in reversed(self.session.get("actions") or []):
                if act.get("action") == "train":
                    train_result = act.get("result") or {}
                    break

            ckpt_path = train_result.get("checkpoint_path")
            ckpt_run_id = train_result.get("run_id")
            ckpt_metrics = train_result.get("metrics") or {}

            # When diagnose returns evaluate (no train result),
            # resolve latest checkpoint from checkpoints/latest so evaluate chain can run.
            if not ckpt_path:
                try:
                    from forge.skills.checkpoint_tracker import (
                        resolve_latest_checkpoint, DEFAULT_CHECKPOINT_BASE,
                    )
                    ckpt_name = resolve_latest_checkpoint(DEFAULT_CHECKPOINT_BASE)
                    if ckpt_name:
                        ckpt_path = os.path.join(DEFAULT_CHECKPOINT_BASE, ckpt_name)
                        ckpt_run_id = ckpt_run_id or ckpt_name
                        # Read training metrics from metrics.json
                        m_path = os.path.join(ckpt_path, "metrics.json")
                        if os.path.isfile(m_path):
                            try:
                                with open(m_path, "r", encoding="utf-8") as _f:
                                    ckpt_metrics = _json.loads(_f.read())
                            except Exception:
                                pass
                        logger.info(
                            "evaluate: diagnose=evaluate (no train_result), "
                            "using latest ckpt %s",
                            ckpt_name,
                        )
                except Exception as _ce:
                    logger.warning("evaluate: latest ckpt resolve failed: %s", _ce)

            checkpoint_dict: Dict[str, Any] = {
                "path": ckpt_path,
                "run_id": ckpt_run_id,
                "metrics": ckpt_metrics or {},
            }

            # Build session_state (with actions for _extract_train_count)
            session_state_for_eval: Dict[str, Any] = {
                "session_id": self.session.get("round", 0),
                "actions": self.session.get("actions") or [],
                "goal_id": self.persistent.data.get("goal_id")
                or self.persistent.data.get("task_id"),
            }
            # Pass through persistent training count
            try:
                session_state_for_eval["persistent"] = {
                    "training_attempts": (
                        self.persistent.data.get("training_attempts", 0)
                    ),
                }
            except Exception:
                pass

            result = evaluate_skill.execute(
                checkpoint_dict, session_state_for_eval, level="auto",
            )
            self._record_action("evaluate", result)
        except Exception as e:
            logger.warning(f"evaluate step failed: {e}")
            self._record_action("evaluate", {"ok": False, "error": str(e)})

    def _step_decide(self) -> None:
        """Step 6: decision (3 consecutive no-progress -> escalate, C3).

        Contract:
          - call think.decide.decide_next(eval_result, training_history, persistent)
          - write to session.actions audit
          - write should_update_state back to persistent.data
          - precise state machine transition (by decision.action field):
              continue / done / wait / oom (converts to escalate) ->
                prefer next_action (wait / train / retrain):
                  wait -> WAITING
                  train / retrain -> IDLE (new cycle begins)
              rollback -> ADJUSTING
              escalate -> ESCALATE
              no_eval / error -> IDLE + degraded=True
        """
        try:
            eval_result = None
            for act in reversed(self.session.get("actions") or []):
                if act.get("action") == "evaluate":
                    eval_result = act.get("result")
                    break

            training_history = self.persistent.data.get("training_history", [])
            decision = decide_next(eval_result, training_history, self.persistent.data)

            self._record_action("decide", decision)

            # Write decision state back (C3: consecutive_no_progress)
            updates = decision.get("should_update_state", {}) or {}
            for k, v in updates.items():
                self.persistent.data[k] = v

            # Precise transition by decision.action field (rather than piling ESCALATE)
            action = decision.get("action") or decision.get("decision", "no_eval")
            next_action = decision.get("next_action", "wait")

            # Priority: action > next_action
            if action == "rollback":
                self.session.transition_to("ADJUSTING")
            elif action == "escalate":
                # Self-heal: after ESCALATE auto-reset retry (max 3 times), only truly stop and wait for human beyond that
                esc_count = int(self.persistent.data.get("escalation_count", 0) or 0)
                if esc_count < 3:
                    self.persistent.data["escalation_count"] = esc_count + 1
                    self.persistent.data["consecutive_no_progress"] = 0
                    self.persistent.data["consecutive_invalid_adjusts"] = 0
                    try:
                        self.persistent.save()
                    except Exception as _e:
                        logger.warning(f"persistent.save failed: {_e}")
                    logger.warning(
                        f"ESCALATE self-heal #{esc_count + 1}/3: reset counters, auto retry"
                    )
                    self.session.transition_to("IDLE")
                else:
                    self.session.transition_to("ESCALATE")  # still no progress after 3 self-heals -> truly stop and wait for human
            elif action in ("continue", "done", "wait"):
                # continue / done / wait -> look at next_action
                if next_action in ("train", "retrain"):
                    # Next round needs training -> IDLE (new cycle triggered by timer sense -> plan -> train)
                    self.session.transition_to("IDLE")
                else:
                    # wait / escalate (already caught) -> WAITING
                    self.session.transition_to("WAITING")
            elif action in ("no_eval", "error", "oom"):
                # No eval result / decision exception / OOM -> IDLE + degraded
                self.session.transition_to("IDLE")
                if action in ("error", "oom"):
                    self.session.set("degraded", True)
            else:
                # Fallback: unknown action -> IDLE
                logger.warning(f"unknown decision action: {action}")
                self.session.transition_to("IDLE")
            # P4 deploy/rollback activation: execute after decision
            if action == "rollback":
                try:
                    # Use keyword args to avoid dict landing in reason field
                    ckpt_id = decision.get("checkpoint_id")
                    rr = rollback_skill.execute(
                        target_version=ckpt_id,
                        reason=decision.get("reason", "auto_rollback"),
                    )
                    self._record_action("rollback", rr)
                    logger.info("rollback executed: %s", rr.get("ok"))
                except Exception as _re:
                    logger.warning("rollback skill failed: %s", _re)
                    self._record_action("rollback", {"ok": False, "error": str(_re)})

            if action == "done":
                # deploy gate check before deploying
                _eval = None
                for _a in reversed(self.session.get("actions") or []):
                    if _a.get("action") == "evaluate":
                        _eval = _a.get("result")
                        break
                _ollama = (self.session.get("status") or {}).get("external") or {}
                _baseline = self.persistent.data.get("best_score") or None
                _dok, _dreason = check_deploy(_eval or {}, _ollama, _baseline)
                if _dok:
                    try:
                        _ckpt = decision.get("checkpoint_path")
                        _dr = deploy_skill.execute(_ckpt, _eval)
                        self._record_action("deploy", _dr)
                        logger.info("deploy executed: %s", _dr.get("ok"))
                    except Exception as _de:
                        logger.warning("deploy skill failed: %s", _de)
                        self._record_action("deploy", {"ok": False, "error": str(_de)})
                else:
                    logger.warning("deploy blocked by gate: %s", _dreason)
                    self._record_action("deploy", {"ok": False, "blocked": _dreason})

        except Exception as e:
            logger.warning(f"decide step failed: {e}")
            self._record_action("decide", {"decision": "error", "error": str(e)})
            self.session.transition_to("IDLE")
            self.session.set("degraded", True)

    def _step_learn(self) -> None:
        """Step 7: experience recording.

        Contract:
          - call think.learn.record_experience(status, diagnosis, actions)
          - write to experience.db
          - exception -> log + skip
        """
        try:
            status = self.session.get("status", {})
            diagnosis = self.session.get("diagnosis", {})
            actions = self.session.get("actions", [])
            result = record_experience(status, diagnosis, actions)
            self._record_action("learn", result)
        except Exception as e:
            logger.warning(f"learn step failed: {e}")
            self._record_action("learn", {"written": False, "error": str(e)})

    def _step_notify(self) -> None:
        """Step 8: notification (H6 history fallback).

        Contract:
          - only call notify.send_card on anomaly/degradation
          - successful training -> silent
          - exception -> write notify_history.jsonl fallback
        """
        try:
            diag = self.session.get("diagnosis", {})
            overall = diag.get("overall_status", "ok")
            if overall in ("critical", "warning"):
                notify_module.send_card(
                    title=f"Forge anomaly ({overall})",
                    body=self.session.status_summary,
                    severity=overall,
                )
            elif self.session.get("degraded", False):
                notify_module.send_card(
                    title="Forge degraded running",
                    body=f"degrade takeover, diagnosis source: {diag.get('diagnosis_source')}",
                    severity="warning",
                )
            # ok silent
        except Exception as e:
            # H6: notification failure already covered by notify._append_history
            logger.warning(f"notify step failed: {e}")

    # ── Main loop (LoopAgent) ─────────────────────────────

    def run_loop(self) -> str:
        """Main loop — triggered by systemd timer, each run is one full cycle (P3 8-step pipeline).

        Steps:
          0. reset session
          1. check_preconditions
          2. sense (6 probes)
          3-10. 8 steps: experience -> diagnose -> plan -> train
                -> evaluate -> decide -> learn -> notify
        """
        self.session.reset()

        # ── fcntl file lock to prevent concurrency ──
        # lock_fh as local variable, on run_loop return (any path) CPython refcount
        # auto-closes fd -> releases flock, equivalent to try/finally without reordering function body.
        lock_fh = None
        try:
            import fcntl
            import os as _os
            lockfile = os.path.expanduser("~/.forge/.loop.lock")
            lock_fh = open(lockfile, "w")
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError):
                # Check whether the PID in lock file is still alive,
                # if dead (zombie lock) auto-clean + retry, avoid crashed old process blocking new loop.
                _stale_pids = []
                try:
                    with open(lockfile, "r") as _lf:
                        _stale_pid = int(_lf.read().strip() or "0")
                    if _stale_pid > 0:
                        # Only accept if /proc/<pid> exists + cmdline contains forge
                        _proc_cmdline = Path(f"/proc/{_stale_pid}/cmdline")
                        if not _proc_cmdline.exists():
                            _stale_pids.append(_stale_pid)
                        else:
                            try:
                                _cmdline = _proc_cmdline.read_text(errors="ignore")
                                if "forge" not in _cmdline:
                                    _stale_pids.append(_stale_pid)
                            except Exception:
                                _stale_pids.append(_stale_pid)
                except (FileNotFoundError, ValueError, PermissionError):
                    pass
                if _stale_pids:
                    logger.warning(f"stale loop lock detected (dead pid {_stale_pids}); cleaning + retrying")
                    lock_fh.close()
                    try:
                        _os.remove(lockfile)
                    except FileNotFoundError:
                        pass
                    # Retry once
                    lock_fh = open(lockfile, "w")
                    try:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        logger.info("loop lock acquired after stale cleanup")
                    except (BlockingIOError, OSError):
                        logger.warning("another loop is running, exiting (after stale retry)")
                        self.session.set("exit_reason", "locked")
                        return "locked"
                else:
                    logger.warning("another loop is running, exiting")
                    self.session.set("exit_reason", "locked")
                    return "locked"
        except ImportError:
            logger.warning("fcntl unavailable, skipping loop lock (non-fatal)")
            lock_fh = None

            # Write current PID into lock file,
            # so the stale detection above can judge whether lock owner is alive.
            try:
                lock_fh.write(str(_os.getpid()))
                lock_fh.flush()
            except Exception:
                pass

        # ── 1. Pre-flight ──
        try:
            ok, reason = self.check_preconditions()
        except Exception as e:
            ok, reason = False, f"precondition exception: {e}"

        if ok:
            try:
                self.persistent.data["consecutive_failures"] = 0
                self.persistent.save()
            except Exception as e:
                logger.warning(f"persistent.save failed: {e}")

        if not ok:
            logger.error(f"preconditions failed: {reason}")
            self.session.set("exit_reason", f"precondition_blocked: {reason}")
            try:
                self.persistent.data["consecutive_failures"] = (
                    self.persistent.data.get("consecutive_failures", 0) + 1
                )
                self.persistent.save()
            except Exception as e:
                logger.warning(f"persistent.save failed: {e}")
            return self.session.get("exit_reason")

        # ── 2. Sense ──
        try:
            self.sense()
        except Exception as e:
            logger.error(f"sense failed catastrophically: {e}")
            self.session.set("exit_reason", f"sense_crashed: {e}")
            return self.session.get("exit_reason")

        # ── goal_id three-source unification ──
        # From YAML task_id -> senses/goal.py -> session.status.goal.goal_id
        # -> sync to persistent.goal_id (single source of truth)
        try:
            goal_status = (self.session.get("status") or {}).get("goal") or {}
            goal_id = goal_status.get("goal_id")
            if goal_id:
                self.session.set("goal_id", goal_id)
                if self.persistent.data.get("goal_id") != goal_id:
                    self.persistent.data["goal_id"] = goal_id
                    self.persistent.save()
            # Sync goal_threshold from goal top-level to persistent for decide to read
            goal_threshold = goal_status.get("goal_threshold")
            if goal_threshold is not None:
                self.persistent.data["goal_threshold"] = goal_threshold
        except Exception as e:
            logger.warning(f"goal_id sync failed: {e}")

        # ── Plan B: three React agents (collect -> train -> audit) ──
        # Single 10-step pipeline -> multi-agent delegate (context isolation + clear responsibility)
        #   CollectAgent: is data enough -> collect
        #   TrainAgent:   should we train -> train + evaluate
        #   AuditAgent:   target met -> decide + learn (validator, issues correction signal)
        from agents import CollectAgent, TrainAgent, AuditAgent  # noqa: E402
        agent_runners = [
            ("collect", CollectAgent()),
            ("train",   TrainAgent()),
            ("audit",   AuditAgent()),
        ]
        for name, runner in agent_runners:
            try:
                result = runner.run(self)
                self._record_action(f"{name}_agent", result)
            except Exception as e:
                logger.warning(f"agent {name} failed: {e}")
                self.session.set(f"{name}_error", str(e))

        # notify separately (orchestration layer wrap-up)
        try:
            self._step_notify()
        except Exception as e:
            logger.warning(f"notify step failed: {e}")

        # ── State machine wrap-up ──
        phase = self.session.get("state_phase", "IDLE")
        if phase == "IDLE":
            self.session.set("exit_reason", "p3_loop_done_idle")

        # ── Persist metadata ──
        try:
            self.persistent.data["last_run"] = time.time()
            self.persistent.data["last_run_status"] = (
                "ok" if not self.session.get("degraded") else "degraded"
            )
            self.persistent.save()
        except Exception as e:
            logger.warning(f"persistent save failed: {e}")

        logger.info(f"loop done: {self.session.get('exit_reason')}")
        return self.session.get("exit_reason")

    # ── Health report ───────────────────────

    def write_health_report(self) -> dict:
        """Write team_health.json — for monitor inspection.

        Atomic write (.tmp + os.replace).
        6-probe top-level keys: gpu, data, model, training, external, goal.
        Lesson: this function itself failing must not bring down the loop.
        """
        try:
            status = self.session.get("status", {})
            diagnosis = self.session.get("diagnosis", {})

            gpu = status.get("gpu", {})
            gpu_ok = gpu.get("available", False)

            overall = "ok" if gpu_ok else "degraded"

            report = {
                "ts": datetime.utcnow().isoformat() + "Z",
                "agent": "forge",
                "version": "0.4.0-p3+deploy",
               "status": overall,
                "state_machine_phase": self.session.get("state_phase"),
                "exit_reason": self.session.get("exit_reason"),
                "degraded": self.session.get("degraded", False),
               "goal_id": (
                   self.session.get("goal_id")
                   or self.persistent.data.get("goal_id")
                   or (status.get("goal") or {}).get("goal_id")
               ),
                # 6-probe top-level keys
                "gpu": {
                    "available": gpu_ok,
                    "count": gpu.get("count", 0),
                    "vram_total_gb": gpu.get("vram_total_gb"),
                    "vram_used_gb": gpu.get("vram_used_gb"),
                    "vram_avail_gb": gpu.get("vram_avail_gb"),
                    "temp_c": gpu.get("temp_c"),
                    "util_pct": gpu.get("util_pct"),
                    "power_w": gpu.get("power_w"),
                },
                "data": status.get("data", {}),
                "model": status.get("model", {}),
                "training": status.get("training", {}),
                "external": status.get("external", {}),
                "goal": status.get("goal", {}),
                "diagnosis": diagnosis,
                "consecutive_failures": (
                    self.persistent.data.get("consecutive_failures", 0)
                ),
                "daily_training_count": (
                    self.persistent.data.get("daily_training_count", 0)
                ),
                "training_attempts": (
                    self.persistent.data.get("training_attempts", 0)
                ),
                "last_train_ts": (
                    self.persistent.data.get("last_train_ts", 0)
                ),
                "flapping_gpu": self.persistent.is_flapping("gpu"),
            }

            # Atomic write
            os.makedirs(os.path.dirname(self.health_report_path), exist_ok=True)
            tmp = self.health_report_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.health_report_path)
            logger.info(f"health report written: {self.health_report_path}")
            return report

        except Exception as e:
            logger.warning(f"write_health_report failed: {e}")
            return {"agent": "forge", "status": "error", "error": str(e)}

    # ── Notify (P5 stub) ───────────────────────────────

    def notify(self) -> None:
        """Notification (P0 stub — only H6 history).

        P5: integrate Feishu webhook.
        """
        try:
            diag = self.session.get("diagnosis", {})
            if diag.get("overall_status") in ("critical", "warning"):
                notify_module.send_card(
                    title=f"Forge anomaly ({diag.get('overall_status')})",
                    body=self.session.status_summary,
                    severity=diag.get("overall_status"),
                )
            elif self.session.get("degraded"):
                notify_module.send_card(
                    title="Forge degraded running",
                    body=f"degrade takeover, diagnosis source: {diag.get('diagnosis_source')}",
                    severity="warning",
                )
            # ok silent, no push
        except Exception as e:
            logger.warning(f"notify failed: {e}")