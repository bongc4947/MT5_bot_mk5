"""find_server.py — try a list of broker server names against your credentials.

Many MT5 brokers expose multiple demo / live servers (ICMarketsSC-Demo,
ICMarketsSC-Demo01, ICMarketsSC-Demo02, ...) and the Python package needs
the EXACT string. This script probes each and reports which one auths.

Run:
    python -m scripts.find_server --login 52874501 --password-file ~/.mt5_pw.txt
    python -m scripts.find_server --login 12345 --password "..." --broker icmarkets
    python -m scripts.find_server --login 12345 --password "..." --servers FooBar-Demo BarBaz-Live
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

# Common server names per broker — extend as needed.
KNOWN_SERVERS: dict[str, list[str]] = {
    "icmarkets": [
        # Raw / Standard demos (Seychelles entity)
        "ICMarketsSC-Demo",
        "ICMarketsSC-Demo01",
        "ICMarketsSC-Demo02",
        "ICMarketsSC-Demo03",
        "ICMarketsSC-Demo04",
        "ICMarketsSC-Demo05",
        "ICMarketsSC-Demo06",
        # EU entity (CySEC)
        "ICMarketsEU-Demo",
        "ICMarketsEU-Live",
        # Live (Seychelles)
        "ICMarketsSC-Live01",
        "ICMarketsSC-Live02",
        "ICMarketsSC-Live03",
        "ICMarketsSC-Live04",
        "ICMarketsSC-Live05",
        "ICMarketsSC-Live06",
        "ICMarketsSC-Live07",
        "ICMarketsSC-Live08",
        # Older naming (pre-2023)
        "ICMarkets-Demo",
        "ICMarkets-Live",
        "ICMarkets-MT5",
        "ICMarkets-MT5-2",
    ],
    "pepperstone": [
        "Pepperstone-Demo", "Pepperstone-Demo01", "Pepperstone-Demo02",
        "Pepperstone-Live", "Pepperstone-Live01", "Pepperstone-Live02",
        "Pepperstone-Edge01", "Pepperstone-Edge02",
    ],
    "tickmill": [
        "Tickmill-Demo", "TickmillUK-Demo", "Tickmill-Live", "TickmillUK-Live",
        "Tickmill-Demo01", "Tickmill-Demo02",
    ],
    "fxopen": [
        "FXOpen-Demo", "FXOpen-Live", "FXOpen-ECN-Demo", "FXOpen-ECN-Live",
    ],
    "darwinex": [
        "Darwinex-Demo", "Darwinex-Live",
    ],
}


def _resolve_password(args) -> str | None:
    if args.password_env:
        return os.environ.get(args.password_env, args.password)
    if args.password_file:
        return args.password_file.read_text(encoding="utf-8").strip()
    return args.password


def _probe(mt5, login: int, password: str, server: str,
           path: str | None = None) -> tuple[bool, str]:
    """Try a single (login, server, password) tuple. Returns (ok, detail)."""
    init_kwargs: dict = {"login": login, "server": server, "password": password}
    if path:
        init_kwargs["path"] = path
    try:
        ok = mt5.initialize(**init_kwargs)
    except Exception as e:
        return False, f"exception: {e!r}"
    if not ok:
        err = mt5.last_error()
        try: mt5.shutdown()
        except Exception: pass
        return False, f"err={err}"
    info = None
    try:
        info = mt5.account_info()
    finally:
        try: mt5.shutdown()
        except Exception: pass
    if info is None:
        return False, "auth ok but account_info() empty"
    return True, (f"login={info.login} server={info.server!r} "
                  f"name={info.name!r} balance={info.balance:.2f} {info.currency}")


def _main(argv):
    p = argparse.ArgumentParser(description="Probe a list of MT5 servers for your account.")
    p.add_argument("--login",    type=int, required=True)
    p.add_argument("--password", type=str)
    p.add_argument("--password-env",  type=str)
    p.add_argument("--password-file", type=Path)
    p.add_argument("--mt5-path", type=str, help="terminal64.exe (use when multiple installs)")
    p.add_argument("--broker", choices=sorted(KNOWN_SERVERS.keys()),
                   default="icmarkets", help="default = icmarkets")
    p.add_argument("--servers", nargs="+", default=None,
                   help="explicit list of servers to try (overrides --broker)")
    args = p.parse_args(argv)

    pw = _resolve_password(args)
    if not pw:
        print("[fatal] no password (use --password / --password-env / --password-file)")
        return 1

    try:
        import MetaTrader5 as mt5
    except Exception as e:
        print(f"[fatal] MetaTrader5 package not importable: {e}")
        print("  Install: pip install MetaTrader5")
        return 1

    candidates = list(args.servers) if args.servers else KNOWN_SERVERS[args.broker]
    print(f"=== Probing {len(candidates)} servers for login={args.login} ===\n")
    matched: list[tuple[str, str]] = []
    for srv in candidates:
        ok, detail = _probe(mt5, args.login, pw, srv, path=args.mt5_path)
        flag = "OK  " if ok else "FAIL"
        print(f"  [{flag}] {srv:<32}  {detail}")
        if ok:
            matched.append((srv, detail))
        # Tiny pause to avoid being rate-limited by the broker
        import time as _t; _t.sleep(0.3)

    print()
    if not matched:
        print("=== NO server matched. Most likely causes (in order): ===")
        print("  1. Wrong PASSWORD. Verify in your broker portal; copy-paste afresh.")
        print("  2. Account is LIVE not demo (or vice versa) — try --broker icmarkets")
        print("     then re-run with --servers ICMarketsSC-Live01 ICMarketsSC-Live02 ...")
        print("  3. Wrong LOGIN number.")
        print("  4. Account expired or was deleted by the broker.")
        return 2

    print("=== MATCH FOUND ===")
    for srv, detail in matched:
        print(f"  Use --server {srv}")
        print(f"     {detail}")
    print()
    print("Save the working server in run_live.bat (set SERVER=...) and re-run:")
    print(f"  set SERVER={matched[0][0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
