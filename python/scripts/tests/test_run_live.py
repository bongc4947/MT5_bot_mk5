"""End-to-end smoke for scripts.run_live --dry-run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_run_live_dry_run_completes(tmp_path):
    """Spawn the entrypoint with --dry-run --duration-s 2 and assert clean exit."""
    cwd = Path(__file__).resolve().parents[2]   # python/
    env_kill = tmp_path / "kill.json"
    cmd = [sys.executable, "-m", "scripts.run_live",
           "--symbols", "EURUSD",
           "--dry-run",
           "--duration-s", "2",
           "--poll-s", "0.1",
           "--watchdog-s", "60",
           "--logs-dir", str(tmp_path / "logs"),
           "--state-dir", str(tmp_path / "state"),
           "--models-dir", str(tmp_path / "models"),
           "--kill-path", str(env_kill)]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"stderr:\n{r.stderr}"
    assert "[run_live] entering loop" in r.stdout
    assert "[run_live] done" in r.stdout
    # Should have logged at least one event
    log_files = list((tmp_path / "logs").glob("events_*.jsonl"))
    assert log_files, f"no log file produced; stdout:\n{r.stdout}"
