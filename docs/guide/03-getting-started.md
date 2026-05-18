# 3. Getting started

*A setup checklist. It assumes no programming experience — but it does take
patience. Read it all the way through once before starting.*

## What you will need

- A Windows PC.
- **MetaTrader 5** installed (free, from your broker or metatrader5.com).
- A **demo (practice) account** with a broker — free, uses pretend money.
  IC Markets, Pepperstone, and many others offer these.
- **Python** installed (free, from python.org — version 3.11 or newer).
- A free **Kaggle** account (kaggle.com) for the cloud training step.
- About an hour, the first time.

## Step 1 — Get the program onto your PC

Download this project (the green **Code** button on GitHub → **Download ZIP**)
and unzip it somewhere simple, like `C:\MT5_bot_mk5`.

## Step 2 — Install the software it needs

Open a terminal in that folder (Shift + right-click the folder → "Open in
Terminal") and run:

```
pip install -r requirements.txt
```

This downloads the free libraries the program uses. It runs once.

## Step 3 — Check it works

Still in the terminal, run:

```
python tools/run_smoke.py
```

This is a **self-test**. It runs the whole system end-to-end on pretend data
and should finish with:

```
 SMOKE TEST PASSED -- mk5 prototype, all components composed
```

If you see that, the program is healthy on your machine.

## Step 4 — Train an AI model (in the cloud, free)

The program needs an AI model file to make decisions. You create one on
Kaggle:

1. Open the file [python/cloud/CELLS_TEMPLATE.md](../../python/cloud/CELLS_TEMPLATE.md).
   It contains one block of code and full instructions.
2. On Kaggle, create a new Notebook, turn the **GPU** on
   (Settings → Accelerator → GPU).
3. Paste the code block into a cell and run it.
4. When it finishes, download the model files it produced (they end in
   `.onnx`).

The block detects the cloud hardware automatically and trains the best model
size that hardware allows — you do not configure anything.

> First time? You can run it with no price data attached — it will train on
> synthetic (made-up) data just to prove the process works end-to-end. For a
> real model, attach real price history as described in
> [docs/design/15_cloud_training_and_hardware_tiers.md](../design/15_cloud_training_and_hardware_tiers.md).

## Step 5 — Connect to MetaTrader 5

Put the model files into the program's models folder, then use the three
tools in the [launchers/](../../launchers/) folder, **in order**:

1. **`1-find-server.bat`** — finds which broker server your account uses.
2. **`2-diagnose.bat`** — checks the connection is healthy.
3. **`3-run-live.bat`** — starts the system.

Each tool has setup notes at the top — see
[launchers/README.md](../../launchers/README.md). You only configure your
account number and password once.

## Step 6 — Watch it in simulation mode

`3-run-live.bat` starts in **`--dry-run`** mode on purpose. In this mode the
system does *everything* — reads prices, runs the AI, sizes trades, manages
exits — but **sends no real orders**. Watch it. Read what it prints. Let it
run for a long time. Get comfortable with how it behaves.

## Step 7 — Only then, consider real trading

When — and only when — you have:

- watched it in simulation for a long time,
- understood how it sizes and exits trades,
- tested it on a **demo account** with pretend money,
- and decided you accept the risk,

…you can switch it to live trading by editing `3-run-live.bat` (remove the
`--dry-run` setting). Even then: start small, use money you can afford to
lose, and keep the [emergency runbook](../design/13_emergency_runbook.md)
close.

## If something goes wrong

- The connection fails → run `2-diagnose.bat`; it pinpoints the problem.
- You need to stop everything now → see the
  [emergency runbook](../design/13_emergency_runbook.md).
- A word makes no sense → the [glossary](04-glossary.md).

---

**Next:** [4. Glossary](04-glossary.md). Or revisit
[2. How it works](02-how-it-works.md).
