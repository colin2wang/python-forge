"""evaluate.__main__ — `python3 -m skills.evaluate` CLI entry

Delegates to lm_eval_runner.main() for multi-model comparison. Python 3.12+
does not execute the package __init__.py's `if __name__ == "__main__"` block,
so a __main__.py is required for `python3 -m skills.evaluate` to work.
"""
from .lm_eval_runner import main


if __name__ == "__main__":
    main()