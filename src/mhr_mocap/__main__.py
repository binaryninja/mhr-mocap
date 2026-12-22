"""Allow invoking `python -m mhr_mocap ...`."""

from mhr_mocap.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
