# 08 — Consolidated Research Sources

All citations from the research that informed mk5 design, grouped by topic.

---

## MetaTrader 5 / Python integration

- [Official MetaTrader5 Python docs](https://www.mql5.com/en/docs/python_metatrader5)
- [MetaTrader5 PyPI](https://pypi.org/project/MetaTrader5/)
- [Direct Python access to MT5 streams (MQL5 article)](https://www.mql5.com/en/articles/19065)
- [MT5 millisecond tick bridge](https://github.com/UmaisZahid/MetaTrader-Python-Tick-Acquisition)
- [Darwinex ZeroMQ ↔ MT5 connector](https://www.darwinex.com/algorithmic-trading/zeromq-metatrader)
- [dwx-zeromq-connector wiki](https://deepwiki.com/darwinex/dwx-zeromq-connector)
- [Testing LLM-Driven Trading on MT5 (Jan 2026 Medium)](https://medium.com/@thibauld1263/table-of-contents-f92f9ae840de)
- [MetaApi (cloud MT5 alternative)](https://metaapi.cloud/)

## Multi-agent / LLM trading frameworks (informational; not used in mk5)

- [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents)
- [HKUDS/AI-Trader](https://github.com/HKUDS/AI-Trader)
- [HKUDS/Vibe-Trading](https://github.com/HKUDS/Vibe-Trading)
- [HedgeAgents — multi-agent hedging](https://arxiv.org/html/2502.13165v1)
- [QuantAgent — price-driven multi-agent LLMs](https://openreview.net/pdf/873b287eb460fbd3ca55b52474ab8b4256296938.pdf)
- [chengshuxiao/Fork-TradingAgents-CN](https://github.com/chengshuxiao/Fork-TradingAgents-CN)

## MCP servers for MT5

- [ariadng/metatrader-mcp-server](https://github.com/ariadng/metatrader-mcp-server)
- [Qoyyuum/mcp-metatrader5-server](https://github.com/Qoyyuum/mcp-metatrader5-server)

## End-to-end MT5 bots (reference)

- [ilahuerta-IA/mt5_live_trading_bot](https://github.com/ilahuerta-IA/mt5_live_trading_bot)
- [Tzigger/MT5_trading_bot](https://github.com/Tzigger/MT5_trading_bot)
- [carlosrod723/MQL5-Trading-Bot](https://github.com/carlosrod723/MQL5-Trading-Bot)
- [veron-solutions/Forex-Trading-Bot](https://github.com/veron-solutions/Forex-Trading-Bot)

## Limit order book / microstructure models

- [TLOB paper](https://arxiv.org/abs/2502.15757) · [TLOB code](https://github.com/LeonardoBerti00/TLOB)
- [LiT — LOB transformer (Frontiers AI 2025)](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1616485/full)
- [DeepLOB / microstructural guide](https://arxiv.org/html/2403.09267v4)
- [LOB forecasting microstructural review (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12315853/)
- [VLSTM / low-latency AI paper](https://eudoxuspress.com/index.php/pub/article/download/4599/3413/9201)
- [LOB regime scanner (HMM on OFI/VPIN/Kyle's λ)](https://github.com/CameronScarpati/lob-regime-scanner)

## Microstructure features

- [VPIN explainer](https://www.visualhft.com/post/volume-synchronized-probability-of-informed-trading-vpin)
- [Order flow toxicity → regime transitions](https://www.visualhft.com/blog/vpin-real-time-order-toxicity-what-your-execution-stack-cannot-see)
- [Bitcoin order flow toxicity & price jumps](https://www.sciencedirect.com/science/article/pii/S0275531925004192)

## Patents (trading systems / risk gates / NLP)

- [US20240412289 — operating-condition rules](https://patents.justia.com/patent/20240412289)
- [US8140416B2 — algorithmic trading system](https://patents.google.com/patent/US8140416B2/en)
- [US8571967B1 — algorithmic trading strategies](https://patents.google.com/patent/US8571967B1/en)
- [US20220092697A1 — earnings-call deep learning](https://patents.google.com/patent/US20220092697A1/en)
- [USPTO AI Patent Dataset](https://www.uspto.gov/ip-policy/economic-research/research-datasets/artificial-intelligence-patent-dataset)
- [FMeasure HFT/algo-trading patent index](https://www.fmeasure.com/2020/07/patents-on-algorithmic-trading-high-frequency-trading/)

## Risk management / sizing

- [Risk-constrained Kelly criterion (Busseti)](https://blog.quantinsti.com/risk-constrained-kelly-criterion/)
- [Adaptive Kelly + VaR/CVaR study](https://arxiv.org/pdf/2508.16598)
- [RL + Inverse RL chapter, CFA Institute 2025](https://rpc.cfainstitute.org/research/foundation/2025/chapter-6-reinforcement-learning-inverse-reinforcement-learning)
- [Distributional RL for hedging portfolios](https://arxiv.org/html/2407.10903)
- [Distributional RL for gamma/vega hedging](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2023.1129370/full)
- [Behavioral DRL for portfolio (Nature Sci Reports 2026)](https://www.nature.com/articles/s41598-026-35902-x)
- [Portfolio heat management](https://protraderdashboard.com/blog/portfolio-heat-management/)

## Self-update / drift / online learning

- [Incremental RL + SSL for trading (IFF-DRL)](https://www.sciencedirect.com/science/article/abs/pii/S0957417425019165)
- [Concept drift detection (Wikipedia overview)](https://en.wikipedia.org/wiki/Concept_drift)
- [Self-evaluating model drift detection](https://deepai.org/publication/automating-concept-drift-detection-by-self-evaluating-predictive-model-degradation)

## Optimal stopping / exits

- [Optimal trading with a trailing stop (Leung)](https://arxiv.org/abs/1701.03960)
- [Triple-barrier + time-exit strategies](https://medium.com/@jpolec_72972/stop-loss-take-profit-triple-barrier-time-exit-advanced-strategies-for-backtesting-8b51836ec5a2)

## Cross-asset / pairs trading

- [Cross-asset correlation shifts (Permutable)](https://permutable.ai/portfolio-analysis-cross-asset-correlation/)
- [Cointegration pairs trading data needs](https://link.springer.com/article/10.1007/s10614-023-10539-4)
- [DL pairs trading time-series methods](https://www.sciencedirect.com/science/article/pii/S2405918826000024)
- [Hierarchical DL pairs trading w/ attention + GNN](https://www.sciencedirect.com/science/article/abs/pii/S0957417425021153)
- [DL-based pairs trading on cointegrated crypto](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2026.1749337/full)

## Data sources

### Tick / OHLCV
- [Dukascopy historical export](https://www.dukascopy.com/swiss/english/marketwatch/historical/)
- [dukascopy-node CLI](https://github.com/Leo4815162342/dukascopy-node)
- [dukascopy-python](https://pypi.org/project/dukascopy-python/)
- [Tickstory free Dukascopy mirror](https://tickstory.com/)
- [MarketData Hub free OHLC + tick](https://marketdata-hub.web.app/)
- [FirstRate Data 20-yr intraday](https://firstratedata.com/)

### L2 / order book
- [Tardis.dev — crypto L2/L3](https://tardis.dev/) · [Tardis docs](https://docs.tardis.dev/faq/data)
- [CoinAPI flat-files](https://www.coinapi.io/blog/full-order-book-data-in-crypto)
- [Databento microstructure & MBP-10](https://databento.com/microstructure/level-2-market-data) · [Databento tick data](https://databento.com/tick-data)
- [Bybit free historical L2 (mention via search)](https://www.bybit.com/) — check official docs for current path

## Synthetic / GAN / diffusion

- [Diffusion models for synthetic financial time series (2025)](https://www.tandfonline.com/doi/full/10.1080/14697688.2025.2528697)
- [TTS-GAN financial augmentation](https://arxiv.org/abs/2602.17865)
- [MarketGAN multivariate](https://arxiv.org/html/2601.17773v1)
- [zGAN rare-event synthesis](https://arxiv.org/html/2506.06380v1)
- [Generation of Realistic Synthetic Financial Time-series (ACM)](https://dl.acm.org/doi/10.1145/3501305)

## ONNX in MT5 (legacy, kept for porting reference)

- [How to use ONNX models in MQL5](https://www.mql5.com/en/articles/12373)
- [MQL5 ONNX preparation docs](https://www.mql5.com/en/docs/onnx/onnx_prepare)
- [Mastering ONNX for MQL5 traders](https://www.mql5.com/en/articles/13394)
- [ONNX Trader EA example](https://www.mql5.com/en/code/48482)

## FPGA / ultra-low-latency (out of scope for mk5)

- [Magmio FPGA system](https://www.magmio.com/product)
- [Velvetech: FPGA in HFT](https://velvetech.com/blog/fpga-in-high-frequency-trading/)
- [STAC-T0 benchmark commentary](https://a-teaminsight.com/blog/as-the-latest-fpga-technology-from-amd-sets-the-gold-standard-where-next-for-ultra-low-latency-trading/)
