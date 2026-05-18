"""kill_switch.py — file-based emergency block on new entries.

Writes a JSON marker the live executor polls every tick. While present,
all new entry attempts are refused; existing positions continue normal
SL/TP/trailing management.

CLI:
    python -m ops.kill_switch --reason "model_runaway"   # set
    python -m ops.kill_switch --clear                    # clear
    python -m ops.kill_switch --status                   # check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


DEFAULT_KILL_PATH = Path("kill_switch.json")


@dataclass
class KillSwitchState:
    active:       bool
    reason:       str
    set_at_unix:  float
    set_by:       str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def set_kill(reason: str, *, path: Path = DEFAULT_KILL_PATH,
             set_by: str = "manual") -> KillSwitchState:
    state = KillSwitchState(active=True, reason=reason,
                            set_at_unix=time.time(), set_by=set_by)
    _atomic_write(path, state.to_json())
    return state


def clear_kill(*, path: Path = DEFAULT_KILL_PATH) -> bool:
    if path.exists():
        path.unlink()
        return True
    return False


def is_killed(*, path: Path = DEFAULT_KILL_PATH) -> bool:
    return path.exists()


def get_state(*, path: Path = DEFAULT_KILL_PATH) -> Optional[KillSwitchState]:
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
        return KillSwitchState(**d)
    except Exception:
        return KillSwitchState(active=True, reason="unreadable_state",
                               set_at_unix=path.stat().st_mtime, set_by="unknown")


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="HYDRA mk5 kill-switch control")
    p.add_argument("--reason", help="Set the kill switch with this reason")
    p.add_argument("--clear",  action="store_true", help="Clear the kill switch")
    p.add_argument("--status", action="store_true", help="Check current state")
    p.add_argument("--path",   type=Path, default=DEFAULT_KILL_PATH)
    p.add_argument("--by",     default="cli", help="Operator identifier")
    args = p.parse_args(argv)

    if args.status:
        st = get_state(path=args.path)
        if st is None:
            print("kill_switch: CLEAR")
            return 0
        print(f"kill_switch: ACTIVE\n{st.to_json()}")
        return 0
    if args.clear:
        cleared = clear_kill(path=args.path)
        print(f"kill_switch: {'cleared' if cleared else 'already_clear'}")
        return 0
    if args.reason:
        st = set_kill(args.reason, path=args.path, set_by=args.by)
        print(f"kill_switch: SET\n{st.to_json()}")
        return 0
    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
