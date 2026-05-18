# Launchers — double-click tools

These three tools connect the system to your MetaTrader 5 account. **Run them
in order.** Each one is a `.bat` file: you can double-click it in Windows
Explorer, or run it from a terminal.

## One-time setup

1. **Save your password.** Open Notepad, type *only* your MT5 password
   (nothing else), and save the file as:
   ```
   C:\Users\<you>\.mt5_password.txt
   ```
2. **Set your account number.** Open each `.bat` file in Notepad and change
   the `LOGIN=` line to your MT5 account number.

## The three steps

| Run | File | What it does |
|-----|------|--------------|
| 1st | `1-find-server.bat` | Finds which broker server your account is on. Copy the server name it reports. |
| 2nd | `2-diagnose.bat`     | Checks the connection is healthy (login, symbols, data). Put the server name from step 1 into the `SERVER=` line first. |
| 3rd | `3-run-live.bat`     | Runs the trading system. Starts in **safe simulation mode** (`--dry-run`) — no real orders are sent until you remove that. |

## Safety

- `3-run-live.bat` ships with `--dry-run` on. In that mode it does everything
  *except* place real trades. Watch it for a while before going live.
- To trade for real, open `3-run-live.bat`, change the `MODE=` line from
  `--dry-run` to nothing, and save.
- An emergency stop is always available — see
  [docs/design/13_emergency_runbook.md](../docs/design/13_emergency_runbook.md).
