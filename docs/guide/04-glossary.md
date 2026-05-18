# 4. Glossary

*Plain definitions for the words used in this project. Trading terms and
technical terms, alphabetical.*

**AI model / model.** A file containing a trained pattern-recogniser. HYDRA
mk5's model looks at recent price movement and estimates which way the price
will go. "Training" is how the file is created; "inference" is using it.

**Backtest.** Testing a strategy on *past* price data to see how it would have
performed. Useful, but never a guarantee of future results.

**Broker.** The company that gives you access to the markets and runs the MT5
server your account lives on (e.g. IC Markets).

**Cloud.** Someone else's powerful computers, rented or borrowed over the
internet. HYDRA mk5 uses **Kaggle**, which lends GPUs for free.

**Demo account.** A practice trading account with pretend money. Behaves like
a real account but risks nothing. Always start here.

**Drawdown.** How far the account has fallen from its highest point. A "10%
drawdown" means the balance is 10% below its peak. HYDRA mk5 watches this
closely and reduces or stops trading as it grows.

**Drift.** When the market changes character so much that the AI's training is
out of date and its predictions get worse. HYDRA mk5 has a **drift detector**
that notices this and flags that retraining is due.

**Dry-run / simulation mode.** A mode where the system makes every decision
but sends **no real orders**. The safe way to watch it work. It is the
default.

**GPU.** A graphics chip. Originally for video games, now also the fastest way
to train AI. Training needs a strong one; *running* a trained model does not.

**Inference.** Using a trained AI model to make a prediction. Cheap and fast —
this is what happens on your PC during trading.

**Kaggle.** A free website that, among other things, lends powerful GPUs for
running code. HYDRA mk5 trains its AI there.

**Kill switch.** An emergency stop. One command halts all new trades
immediately. Existing trades are still managed normally.

**Lot.** The unit of trade size. A bigger lot means a bigger position and
bigger gains *or* losses. The **Risk Manager** decides the lot for each trade.

**MetaTrader 5 (MT5).** A free, very popular trading platform. HYDRA mk5
plugs into it to read prices and place trades.

**ONNX.** A standard file format for trained AI models. HYDRA mk5 saves its
models as `.onnx` files so they run fast on almost any computer.

**Pip.** The smallest standard price move in a currency pair. Traders measure
gains and losses in pips.

**Position / trade.** An open bet on the market — "long" (betting the price
rises) or "short" (betting it falls).

**Purged cross-validation.** A careful testing method that prevents the AI
from accidentally "seeing the future" in its own test, which would make it
look better than it really is. HYDRA mk5 uses it so its quality numbers are
honest.

**Risk Manager.** The part of HYDRA mk5 that decides *how much* to stake on
each trade — bigger when conditions are good, smaller or zero when not.

**Sharpe ratio.** A score for how good returns are *relative to how bumpy the
ride was*. Higher is better. A strategy that makes money smoothly scores
better than one that makes the same money with wild swings.

**Stop loss.** A price at which a losing trade is automatically closed, to
cap the loss. HYDRA mk5 sets one on every trade.

**Take profit.** A price at which a winning trade is automatically closed, to
lock in the gain.

**Tier (Small / Medium / Large).** The three sizes HYDRA mk5's AI model comes
in. Bigger tiers can be smarter but need stronger hardware. The system picks
the biggest tier your computer can handle.

**Transformer.** The type of AI architecture HYDRA mk5's model uses — the same
family behind modern AI chat assistants, but here it reads price charts
instead of text.

**Volatility.** How much and how fast prices are moving. High volatility means
a stormy, risky market; low volatility means a calm one. HYDRA mk5 trades
smaller when volatility is high.

---

Back to [1. What is this?](01-what-is-this.md) ·
[2. How it works](02-how-it-works.md) ·
[3. Getting started](03-getting-started.md)
