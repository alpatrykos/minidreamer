"""Support python -m cloudpack without regenerating console scripts."""
from .cli import main

if __name__ == '__main__':
    raise SystemExit(main())
