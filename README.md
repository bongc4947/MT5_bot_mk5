# HYDRA mk5 — an AI trading assistant for MetaTrader 5

HYDRA mk5 is software that can watch the markets and place trades for you
through **MetaTrader 5** (MT5), a popular free trading platform. It uses an
**AI model** to read price patterns and decide when to buy or sell, a
**risk manager** to decide how much to stake, and a set of **safety systems**
that can pause or stop trading automatically.

It is built so the heavy work — *training* the AI — happens for free in the
cloud, while the trained model runs comfortably on an ordinary laptop.

> **Plain-English tour:** if you are not a programmer, start with
> [docs/guide/01-what-is-this.md](docs/guide/01-what-is-this.md). It explains
> everything below without jargon.

---

## What it does, in one picture

```
   ┌─────────────┐     trains the AI      ┌────────────────────┐
   │  The cloud  │  ───────────────────►  │  A trained AI file │
   │ (free GPUs) │   (Kaggle notebook)    │   (a few MB)       │
   └─────────────┘                        └─────────┬──────────┘
                                                    │ download
                                                    ▼
   ┌──────────────────────────────────────────────────────────┐
   │  Your PC                                                   │
   │    • reads live prices from MetaTrader 5                   │
   │    • the AI decides: buy / sell / wait                     │
   │    • the risk manager decides the trade size               │
   │    • exit rules decide when to close                       │
   │    • safety systems watch for trouble and can stop trading │
   └──────────────────────────────────────────────────────────┘
```

## Is it safe to try?

Trading carries real financial risk. HYDRA mk5 is built defensively, but **no
software can remove that risk**. Three things make it safer to explore:

1. **Demo accounts.** MT5 lets you open a free practice account with fake
   money. Use one first.
2. **Simulation mode.** The system starts in `--dry-run` mode — it does
   everything *except* send real orders.
3. **An emergency stop.** A single command halts all new trades immediately.

This project is research and engineering work. **Nothing here is financial
advice.**

## Getting started

| If you are… | Go to |
|---|---|
| Curious what this is | [docs/guide/01-what-is-this.md](docs/guide/01-what-is-this.md) |
| Wondering how it works | [docs/guide/02-how-it-works.md](docs/guide/02-how-it-works.md) |
| Ready to set it up | [docs/guide/03-getting-started.md](docs/guide/03-getting-started.md) |
| Confused by a word | [docs/guide/04-glossary.md](docs/guide/04-glossary.md) |
| A developer | [docs/README.md](docs/README.md) — the full design library |

## What's in this repository

```
MT5_bot_mk5/
├── README.md            ← you are here
├── docs/                ← all documentation
│   ├── guide/           ← plain-English guides (start here)
│   └── design/          ← detailed technical design (15 documents)
├── launchers/           ← double-click tools to connect & run
├── tools/               ← a self-check demo you can run any time
├── configs/             ← settings files
├── python/              ← the program code
├── requirements.txt     ← the list of software the program needs
└── pytest.ini           ← test settings (for developers)
```

## Project status

A **working prototype**. The code is complete enough to train an AI model in
the cloud, run it locally, simulate trading end-to-end, and pass an automated
quality check of **163 tests**. It has not yet been run on a real-money
account, and is not finished — see
[docs/design/14_prototype_status.md](docs/design/14_prototype_status.md) for an
honest breakdown of what is done and what is not.

## For developers

Quick check that everything works on your machine:

```bash
pip install -r requirements.txt
python -m pytest python          # runs the 163-test quality check
python tools/run_smoke.py        # end-to-end demo on synthetic data
```

Training a model in the cloud is a single copy-paste cell — see
[python/cloud/CELLS_TEMPLATE.md](python/cloud/CELLS_TEMPLATE.md). The full
design rationale lives in [docs/design/](docs/design/).
