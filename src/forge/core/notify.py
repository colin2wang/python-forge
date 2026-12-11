"""
notify.py — Forge Feishu notifications + history fallback (PRD §3.6, H6)

P0: stub — only writes notify_history.jsonl, does not actually send to Feishu
P5: integrate Hermes/Feishu webhook

Notification levels (PRD §3.6):
  - Training start   : silent
  - Target reached   : 🎉 card
  - Regression       : ⚠️ alert + details
  - Consecutive fail  : 🔴 escalation
  - GPU anomaly     : 🔴 immediate

H6 fix: notification failure -> write notify_history.jsonl for retry next time.
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, Optional


_HISTORY_PATH = os.path.expanduser("~/.forge/notify_history.jsonl")
_ALERT_LOG = os.path.expanduser("~/.forge/logs/alerts.log")


def send_local_alert(severity: str, message: str) -> bool:
    """Fix 6 (P0): local alerts.log fallback.

    When Feishu webhook is not configured, warning/critical level alerts
    are written to local log, ensuring ESCALATE triggers are not silently
    discarded (can be tailed and pushed by cron hourly).
    """
    try:
        os.makedirs(os.path.dirname(_ALERT_LOG), exist_ok=True)
        with open(_ALERT_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.utcnow().isoformat()}Z] {severity}: {message}\n")
        return True
    except Exception:
        return False


def _append_history(record: Dict[str, Any]):
    """H6 fix: persist notification (success or failure) to jsonl fallback."""
    try:
        os.makedirs(os.path.dirname(_HISTORY_PATH), exist_ok=True)
        with open(_HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # POSTMORTEM lesson: notification failure must not crash the loop
        pass


def send_card(
    title: str,
    body: str,
    severity: str = "info",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """P1-5: connect real Feishu webhook (optional).

    Routing logic:
      1. env `LUBAN_FEISHU_WEBHOOK_URL` set -> POST real card, channel=feishu_webhook
      2. not set -> write history + local alerts.log (warning/critical fallback), channel=stub
      3. any HTTP failure -> fallback to stub, sent=False, error field recorded
    """
    webhook_url = os.environ.get("LUBAN_FEISHU_WEBHOOK_URL", "").strip()
    record = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "title": title,
        "body": body,
        "severity": severity,
        "extra": extra or {},
        "sent": False,
        "channel": "stub",
        "error": None,
    }

    # Path 1: webhook routing
    if webhook_url:
        try:
            import urllib.request as _ur
            card_payload = json.dumps({
                "msg_type": "interactive",
                "card": {
                    "header": {
                        "title": {"tag": "plain_text", "content": title},
                        "template": (
                            "red" if severity == "critical" else
                            "orange" if severity == "warning" else
                            "green" if severity == "success" else "blue"
                        ),
                    },
                    "elements": [
                        {"tag": "markdown", "content": body},
                    ],
                },
            }, ensure_ascii=False).encode("utf-8")
            # P1-5 v2 fix: timeout must be passed to urlopen(), not Request (Py3.12 rejects it)
            req = _ur.Request(
                webhook_url, data=card_payload,
                headers={"Content-Type": "application/json"},
            )
            with _ur.urlopen(req, timeout=10) as resp:
                resp_body = resp.read().decode("utf-8")
            resp_json = json.loads(resp_body)
            # Feishu webhook success response: {"StatusCode": 0, "StatusMessage": "success"}
            if resp_json.get("StatusCode") == 0:
                record["sent"] = True
                record["channel"] = "feishu_webhook"
                _append_history(record)
                return record
            record["error"] = f"feishu_nok: {resp_json}"
        except Exception as _e:
            record["error"] = f"feishu_exc: {type(_e).__name__}: {_e}"

    # Path 2 (including webhook failure fallback): stub writes history + local alerts.log
    _append_history(record)
    if severity in ("warning", "critical"):
        send_local_alert(severity, f"{title}: {body}")
    return record

# ── Phase 3.1: Data pipeline daily report ───────────────────────────────────────

def pipeline_daily_report(chat_id: str, *, goal_id: str = "writer_dual_0.5b_collect_v1",
                          lookback_hours: int = 24) -> Dict[str, Any]:
    """Data pipeline daily report: collect/audit/copyright/index stats for past 24h.

    - Read DB for past 24h new / total / quality distribution
    - Read copyright cleared list (if exists)
    - Call lark-cli im +messages-send to push to chat_id
    - Failure -> write notify_history.jsonl fallback (same as send_card)

    Args:
        chat_id: target chat_id (p2p)
        goal_id: which goal
        lookback_hours: how many hours back

    Returns: {ok, sent, message_id, ts, body, error?}
    """
    import sqlite3
    import subprocess

    body_lines = [
        f"**Forge Data Pipeline Daily Report** ({lookback_hours}h)",
        f"goal_id: `{goal_id}`",
        "",
    ]

    # 1. Read training DB
    db_path = os.path.expanduser("~/.forge/data/training/index.sqlite3")
    db_stats = None
    if os.path.isfile(db_path):
        try:
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM training_index")
                total = cur.fetchone()[0] or 0
                cur.execute(
                    f"SELECT COUNT(*) FROM training_index "
                    f"WHERE created_at >= datetime('now', '-{lookback_hours} hours')"
                )
                new_count = cur.fetchone()[0] or 0
                cur.execute(
                    "SELECT quality_band, COUNT(*) FROM training_index GROUP BY quality_band"
                )
                qdist = {b or 'unknown': c for b, c in cur.fetchall()}
                cur.execute("SELECT MAX(created_at), MAX(source_type) FROM training_index")
                latest_ts, latest_type = cur.fetchone()
                db_stats = {
                    "total": total, "new_count": new_count,
                    "qdist": qdist, "latest_created_at": latest_ts,
                    "latest_source_type": latest_type,
                }
        except Exception as e:
            body_lines.append(f"_DB read error: {e}_")

    if db_stats:
        body_lines.append(f"- **Total samples**: {db_stats['total']}")
        body_lines.append(f"- **New in past {lookback_hours}h**: {db_stats['new_count']}")
        body_lines.append(f"- **Quality distribution**: " + ", ".join(f"{k}={v}" for k, v in db_stats["qdist"].items()))
        if db_stats.get("latest_created_at"):
            body_lines.append(f"- **Latest ingest**: {db_stats['latest_created_at']} ({db_stats.get('latest_source_type')})")
    else:
        body_lines.append("_DB not found — data pipeline has not run collect yet_")

    # 2. Read copyright cleared list
    copyright_path = os.path.expanduser(
        f"~/.forge/data/training/copyright/{goal_id}.jsonl"
    )
    if os.path.isfile(copyright_path):
        try:
            with open(copyright_path, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
            body_lines.append(f"- **Copyright cleared**: {count} docs ({copyright_path})")
        except Exception:
            pass

    body = "\n".join(body_lines)
    ts = datetime.utcnow().isoformat() + "Z"

    record = {
        "ts": ts,
        "title": "pipeline_daily_report",
        "body": body,
        "severity": "info",
        "sent": False,
        "channel": "stub",
    }

    # 3. Call lark-cli to send message
    try:
        r = subprocess.run(
            ["lark-cli", "im", "+messages-send",
             "--chat-id", chat_id,
             "--text", body],
            capture_output=True, text=True, timeout=30,
            env={**os.environ, "LARK_CHANNEL": "1", "LARK_CHANNEL_PROFILE": os.environ.get("LARK_CHANNEL_PROFILE", "default")},
        )
        if r.returncode == 0 and '"ok": true' in r.stdout:
            record["sent"] = True
            record["channel"] = "lark-cli"
            # Extract message_id
            import re
            mid = re.search(r'"message_id":\s*"([^"]+)"', r.stdout)
            if mid:
                record["message_id"] = mid.group(1)
        else:
            record["error"] = (r.stderr or r.stdout)[:500]
    except Exception as e:
        record["error"] = f"lark-cli call failed: {e}"

    _append_history(record)
    return record