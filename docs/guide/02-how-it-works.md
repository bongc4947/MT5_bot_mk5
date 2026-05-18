# 2. How it works

*A walk through what happens, step by step. Still no programming needed.*

## The big picture

There are two separate stages, and they happen at different times on
different computers.

### Stage A — Training (occasionally, in the cloud)

This is where the AI *learns*. You do this every so often — say, once a month,
or when markets change character.

1. You collect **price history** — a record of how prices moved in the past.
2. You upload it to **Kaggle** (a free cloud service with powerful GPUs).
3. You paste **one block of code** into a Kaggle page and press run.
4. Kaggle's GPU teaches the AI by showing it years of price history and
   letting it find patterns. This takes minutes to a couple of hours.
5. Out comes a small **model file** — the trained AI brain. You download it.

You do not need to understand the code. The block is copy-paste, and it
figures out the hardware it has been given on its own.

### Stage B — Trading (continuously, on your PC)

This is where the trained AI is *used*. It runs whenever you want to trade.

Every few seconds, on a loop:

```
   1. Read the latest prices from MetaTrader 5
   2. The AI model looks at recent price movement and estimates:
          "the market is likely to go UP"  (with some confidence level)
   3. The Risk Manager works out the trade size:
          confident + calm market   → a normal-sized trade
          unsure or stormy market    → a smaller trade, or none at all
   4. If a trade is opened, Exit Rules decide when to close it:
          • hit the profit target      → close, take the win
          • hit the loss limit         → close, accept the small loss
          • held too long              → close, move on
   5. The Safety Officer checks everything is healthy
   6. Wait a moment, repeat
```

## The safety systems, explained

HYDRA mk5 has several independent safety nets. They work even if the AI is
having a bad day.

| Safety net | What it watches | What it does |
|---|---|---|
| **Loss limit per day** | How much the account is down today | Shrinks trade sizes; stops new trades if losses get serious |
| **Hard stop** | A larger weekly loss | Closes everything and shuts down until you restart it |
| **Drift detector** | Whether the AI's recent predictions are still accurate | If the AI is going stale, it reduces risk and flags that retraining is due |
| **Kill switch** | You, or an automatic trigger | One command halts all new trades instantly |
| **Watchdog** | Whether the program itself is still responding | If the program freezes, it trips the kill switch automatically |

No single failure is supposed to be able to drain the account. That is the
design intent — see the [emergency runbook](../design/13_emergency_runbook.md)
for exactly what happens in each failure case.

## Why the model comes in three sizes

A bigger AI model can be smarter, but needs more powerful hardware. HYDRA mk5
trains the model in **three sizes** so it always fits the computer you have:

| Size | Nickname | Good for |
|---|---|---|
| Small  | Scout  | Runs on any laptop, even with no graphics card |
| Medium | Hunter | A mid-range gaming PC |
| Large  | Apex   | A strong GPU, or the free cloud GPUs |

The clever part: **the cloud trains the biggest size your free GPU allows,
and the program automatically picks the biggest size your own PC can run.**
The day you upgrade your computer, it uses a bigger model with no changes
needed from you. And it *always* also makes the Small size, so there is always
something that runs on the machine you have today.

## How "the AI" actually decides

The model is a **transformer** — the same kind of AI architecture behind
modern chat assistants. Instead of reading words, it reads **price patterns**:
the recent rises, falls, ranges, and rhythm of the market across several time
scales at once. From those patterns it estimates the probability that the
price will rise.

It learns purely from **price and trading-activity data** — no news headlines,
no economic reports. That is a deliberate choice: those extra data sources
were tested and found to add cost and complication without reliably adding
value.

---

**Next:** [3. Getting started](03-getting-started.md) — how to actually set it
up. Or jump back to [1. What is this?](01-what-is-this.md).
