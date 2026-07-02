"""Entry point: `python -m panda2py ...` dispatches to the CLI."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
