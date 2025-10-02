# Regime‑Aware Order Book Toxicity & Short‑Horizon Prediction

## 1. Introduction / Background

Limit order books (LOBs) record all outstanding buy and sell orders and shape short-term price movements. A simple intuition is that when there are more buyers than sellers, prices should rise. In reality, this isn’t reliable because markets contain noise, hidden orders, and strategic behaviors that often cancel out these imbalances. Measures like VPIN / flow toxicity are used in market microstructure literature to capture this phenomenon. [1]

Research and practice show that predictability is conditional: only in certain states of the order book does imbalance meaningfully translate into future price moves. In calm, balanced markets, forecasting models usually perform no better than chance. But in stressed or “toxic” states — when the book is heavily skewed, cancellations surge, or depth is uneven — these imbalances can become strong predictors of short-term price direction.

Our project explores this idea in cryptocurrency markets. We will (1) cluster order book snapshots into regimes such as balanced vs. toxic using unsupervised methods, and (2) train supervised models to predict the short-horizon mid-price direction within each regime. The key hypothesis is that conditioning on regime reveals predictive signals that are hidden when treating all market states the same. [2]

Dataset: We will use historical order book and trade data from coinbase, available via Kaggle: Cryptocurrency Order Book Dataset. The dataset contains system time, midpoint, spread, buys, sells, distance, bids notional, and much more. Regime discovery needs shape (distances/depth) and behavior (market/limit/cancel flows) which can be calculated using this data. [2][3]

Link: [High-Frequency Crypto Limit Order Book Data](https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data)

---

## 2. Problem Definition

**Problem.** Given a limit order book (LOB) snapshot at time \(t\), can we (a) identify regimes of the book (balanced vs toxic) and (b) predict short‑horizon mid‑price direction (up / down / flat) over 10–60 seconds?

**Motivation.** While it seems obvious that “more buyers = price up,” in practice this fails due to hidden liquidity, cancellations, and noise. Our goal is to show that:

- **Balanced regimes:** order imbalance has little predictive power; prices move randomly.
- **Toxic regimes:** imbalance and cancellations align with future price moves, and ML models can capture this edge.

This project emphasizes **regime‑dependent predictability** and **adverse selection risk**, combining unsupervised regime discovery with supervised forecasting to show when ML can and cannot extract meaningful signals from the order book.

---

## 3. Methods

### Data Preprocessing

1. **Resampling & Alignment:** enforce 1s intervals; handle gaps and duplicates.
2. **Normalization:** z‑score and log transforms to address skew.
3. **Feature Engineering:** spread, midpoint, order imbalance, depth ratios, slope of volume, cancel/market/limit flow, and realized volatility.

### Unsupervised Learning

- **KMeans / Gaussian Mixture Models** to cluster snapshots into regimes.
- **HMM** for regime persistence.
- Interpret centroids to define toxic (high imbalance, high cancels, shallow depth) vs balanced (symmetric, stable depth).

### Supervised Learning

- **Labels:** classify short‑horizon mid‑price moves (up, down, flat) with thresholds.
- **Models:** Logistic Regression, Random Forest / XGBoost, LSTM for sequence modeling.
- **Outputs:** probabilistic predictions (e.g., P(up)=0.62, P(down)=0.25, P(flat)=0.13).
- **Evaluation:** walk‑forward validation to simulate live conditions.

### Linking Regimes to Direction

We test correlation explicitly:

- Compute hit rates by regime.
- Expect ~50% accuracy in balanced (no edge), ~65–70% in toxic (predictive).

### Toy Trading Strategy

To connect statistical results to economic meaning, we implement a **toy backtest**:

- **Rule:** only trade in toxic regimes when model confidence ≥ threshold (e.g., 0.6).
- Long if P(up) ≥ τ, short if P(down) ≥ τ, else flat.
- **Execution:** mid ± ½ spread for entry, mid at horizon exit, include 2–5 bps transaction cost.
- **Baselines:** no‑trade, imbalance‑only rule, ML without regimes, ML in balanced regimes.
- **Metrics:** hit rate, average return/trade, Sharpe ratio, cumulative PnL.

This demonstrates that regime‑aware ML produces positive risk‑adjusted returns, while naïve rules or balanced‑only models do not.

---

## 4. Potential Results & Discussion

**Metrics.** Accuracy, F1, AUROC, Brier score (calibration), regime‑conditioned hit rates, toy strategy Sharpe.

**Expected Results.**

- **Balanced regimes:** accuracy ≈ 50%, PnL ≈ 0.
- **Toxic regimes:** accuracy ~65–70%, toy strategy Sharpe > 0.
- **Novelty:** prove that the “obvious” intuition only holds in certain regimes, and quantify it using ML.

**Ethics & Sustainability.** We will discuss fairness (exploiting toxic states disadvantages liquidity providers) and sustainability (comparing lightweight models vs deep models for performance vs compute efficiency).

---

## 5. References

[1] Easley, D., López de Prado, M. L., & O’Hara, M. (2011). _The Microstructure of the “Flash Crash”: Flow Toxicity, Liquidity Crashes, and the Probability of Informed Trading._ J. Portfolio Management, 37(2), 118–128.  
[2] Cont, R., Kukanov, A., & Stoikov, S. (2014). _The price impact of order book events._ J. Financial Econometrics, 12(1), 47–88.  
[3] Sirignano, J., & Cont, R. (2019). _Universal features of price formation in financial markets: perspectives from deep learning._ Quantitative Finance, 19(9), 1449–1459.  
[4] Zhang, Z., Zohren, S., & Roberts, S. (2018). _DeepLOB: Deep convolutional neural networks for limit order books._ arXiv:1808.03668.
