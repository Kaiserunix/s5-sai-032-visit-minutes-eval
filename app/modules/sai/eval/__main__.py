"""Module runner enabling `python -m app.modules.sai.eval run --task visit_minutes`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
