"""Allow: python -m eval (from repo root with PYTHONPATH=backend)."""
from eval.run import main

if __name__ == "__main__":
    raise SystemExit(main())
