# 1. What is this?

*A plain-English explanation. No programming knowledge needed.*

## The short version

HYDRA mk5 is a program that can **trade financial markets automatically** on
your behalf, through a platform called **MetaTrader 5**.

You may have seen MetaTrader 5 (everyone calls it "MT5"). It is a free app,
used by millions of people, for trading currencies, gold, oil, stock indices,
and cryptocurrencies. Normally a person watches the charts and clicks "buy" or
"sell". HYDRA mk5 does that watching and clicking for you, using an
**artificial-intelligence model** to make the decisions.

## What problem does it solve?

A human trader gets tired, emotional, and can only watch a few charts at once.
A computer program can:

- watch many markets, every second, without fatigue;
- apply exactly the same rules every time, with no panic or greed;
- react in milliseconds.

The hard part is the *decision*: when to buy, when to sell, how much to risk.
That is what the AI model is for.

## The three jobs inside HYDRA mk5

Think of it as a small team:

1. **The Analyst (the AI model).** It studies recent price movement and
   estimates which way the market is likely to go next. This is the
   "brain" — a type of AI called a *transformer*, the same family of
   technology behind modern AI assistants, but here it reads price charts
   instead of text.

2. **The Risk Manager.** Even a good prediction can be wrong. The risk
   manager decides *how much money* to put on each trade — bigger when the
   AI is confident and conditions are calm, smaller (or nothing) when they
   are not. It will never bet the account on a single trade.

3. **The Safety Officer.** It constantly watches for trouble: a losing
   streak, the market behaving strangely, the AI's predictions drifting out
   of date. If something looks wrong, it can shrink trade sizes or stop
   trading entirely.

## Where the work happens

Training an AI model takes a powerful, expensive graphics card. Most laptops
do not have one. HYDRA mk5 solves this by **splitting the work in two**:

- **Training** (teaching the AI) happens **in the cloud, for free**, using a
  service called **Kaggle**, which gives anyone access to powerful GPUs at no
  cost.
- **Running** the trained AI (using it to trade) happens **on your own PC**.
  The finished AI file is tiny — a few megabytes — and runs on an ordinary
  laptop in a fraction of a second.

So you get the benefit of a powerful AI without owning powerful hardware.

## What it is *not*

- **It is not a guaranteed money-maker.** Trading is genuinely risky. Markets
  can and do move against any strategy. This software is built carefully, but
  carefulness is not the same as profit.
- **It is not financial advice.** It is an engineering project.
- **It is not "set and forget".** It needs setting up, monitoring, and
  judgement about when (or whether) to let it trade real money.

## A responsible way to try it

1. Open a **demo account** in MT5 — this uses pretend money, so mistakes cost
   nothing.
2. Run HYDRA mk5 in **simulation mode** first (it is the default). It makes
   every decision but sends no real orders, so you can watch how it behaves.
3. Only consider real money once you have watched it for a long time and
   understand its behaviour — and even then, only money you can afford to lose.

---

**Next:** [2. How it works](02-how-it-works.md) — a look under the hood, still
in plain language.
