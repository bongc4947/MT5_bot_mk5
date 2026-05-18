"""mt5_diag.py — diagnose MT5 connection problems before running the live loop.

Walks through the common failure modes one at a time:
    1. Is the MetaTrader5 package importable?
    2. Can mt5.initialize() succeed without credentials (terminal-only)?
    3. Are credentials accepted with the given server?
    4. Are the requested symbols available in the broker's symbol list?
    5. Does L2 depth work? (Informational — flags whether mk6 / TLOB are viable.)

Run:
    python -m scripts.mt5_diag --login 12345 --server "ICMarketsSC-Demo01" \\
        --password "..." --symbols EURUSD GBPUSD
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _step(n, msg):
    print(f"\n[{n}] {msg}")


def _ok(msg):
    print(f"  OK   {msg}")


def _fail(msg, *, fatal=True):
    print(f"  FAIL {msg}")
    return fatal


def _main(argv):
    p = argparse.ArgumentParser(description="MT5 connection diagnostics")
    p.add_argument("--login",    type=int, required=True)
    p.add_argument("--server",   type=str, required=True)
    p.add_argument("--password", type=str)
    p.add_argument("--password-env",  type=str)
    p.add_argument("--password-file", type=Path)
    p.add_argument("--mt5-path", type=str,
                   help="absolute path to terminal64.exe")
    p.add_argument("--symbols", nargs="+", default=["EURUSD"])
    args = p.parse_args(argv)

    # Resolve password (same logic as run_live.py)
    if args.password_env:
        args.password = os.environ.get(args.password_env, args.password)
    if args.password_file:
        args.password = args.password_file.read_text(encoding="utf-8").strip()
    if not args.password:
        print("[fatal] no password supplied (use --password / --password-env / --password-file)")
        return 1

    print(f"=== MT5 diagnostic — login={args.login} server={args.server!r} ===")

    # 1. import
    _step(1, "Importing MetaTrader5 package")
    try:
        import MetaTrader5 as mt5  # noqa: E402
    except Exception as e:
        _fail(f"package import failed: {e}")
        print("  Install with:  pip install MetaTrader5")
        return 1
    _ok(f"version {mt5.__version__}")

    # 2. plain initialize (terminal up, no auth)
    _step(2, "Probing MT5 terminal (mt5.initialize())")
    init_kwargs = {}
    if args.mt5_path:
        init_kwargs["path"] = args.mt5_path
    if mt5.initialize(**init_kwargs):
        info = mt5.terminal_info()
        _ok(f"terminal up — connected={info.connected if info else 'n/a'}, "
            f"company={getattr(info, 'company', 'n/a')}, build={getattr(info, 'build', 'n/a')}")
        mt5.shutdown()
    else:
        e = mt5.last_error()
        _fail(f"plain initialize failed: {e}")
        if not args.mt5_path:
            print("  Try --mt5-path 'C:\\Program Files\\MetaTrader 5 IC Markets (SC)\\terminal64.exe'")
            print("  (or wherever your IC Markets terminal is installed)")
        return 1

    # 3. authenticated initialize
    _step(3, "Authenticating with broker")
    auth_kwargs = {**init_kwargs, "login": args.login,
                   "server": args.server, "password": args.password}
    if mt5.initialize(**auth_kwargs):
        acct = mt5.account_info()
        if acct:
            _ok(f"authenticated — login={acct.login} server={acct.server!r} "
                f"balance={acct.balance:.2f} {acct.currency}")
        else:
            _ok("authenticated, but account_info() returned None")
    else:
        e = mt5.last_error()
        _fail(f"authentication failed: {e}")
        print("\n  Top causes:")
        print("    - Server name mismatch. Open MT5 manually, File → Login → copy")
        print("      the EXACT server string from the dropdown (case-sensitive).")
        print("    - Password mangled by your shell. Use --password-file or --password-env.")
        print("    - Account expired or not yet activated.")
        return 1

    # 4. symbol checks
    _step(4, f"Checking {len(args.symbols)} symbols")
    bad = []
    for sym in args.symbols:
        if not mt5.symbol_select(sym, True):
            bad.append(sym)
            _fail(f"symbol_select failed for {sym!r}", fatal=False)
            continue
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info and tick:
            _ok(f"{sym}: spread={int(info.spread)}pt bid={tick.bid} ask={tick.ask}")
        else:
            _fail(f"{sym}: no info or tick", fatal=False)
            bad.append(sym)
    if bad:
        print(f"\n  Mismatched symbol names: {bad}")
        print("  Many brokers use suffixes (.r, .raw, _i, etc.). Check Market Watch.")

    # 5. L2 probe (informational)
    _step(5, "L2 order-book probe (mk6 prerequisite — informational)")
    for sym in args.symbols:
        if sym in bad:
            continue
        if mt5.market_book_add(sym):
            import time
            time.sleep(0.5)
            book = mt5.market_book_get(sym)
            n_levels = len(book) if book else 0
            mt5.market_book_release(sym)
            _ok(f"{sym}: {n_levels} L2 levels exposed")
        else:
            print(f"  N/A  {sym}: market_book_add returned False (broker likely top-of-book only)")

    mt5.shutdown()
    print("\n=== Diagnostic complete — connection is healthy ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
