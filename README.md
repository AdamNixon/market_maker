# Market Maker Simulation Repo

This repository contains a market-making simulation framework with agent-based trader behavior, evolving fair price dynamics, and comparative analysis of market maker implementations.

## What has been done

- Defined a synthetic market environment in `market.py`.
- Implemented multiple trader behavior models in `traders.py`.
- Built two versions of a market maker in `market_makers/v1.py` and `market_makers/v2.py`.
- Created an episode runner in `market_makers/__init__.py` to simulate repeated market interactions and collect fill-level data.
- Produced training/validation data files in `data/` from simulated episodes.
- Added a study script in `toxict_study.py` for modeling realized PnL and trade toxicity with scikit-learn.
- Included a Jupyter notebook `model_compare.ipynb` for comparison and analysis of episode results.
- Added a minimal test file in `tests/test_v2.py` to validate market maker behavior.

## Repository structure

- `market.py`
  - `FairPrice` simulates a latent fair value process with random future moves and regime-dependent volatility.
  - `Regime` captures market state parameters like volatility scale, information-trader probability, random-trader probability, and momentum probability.

- `traders.py`
  - `RanTrader`: random trading decisions.
  - `SemiRanTrader`: biased toward trading when the quoted price is favorable relative to fair value.
  - `InfoTrader`: trades based on predicted future fair value when the regime indicates informed flow.
  - `ArbTrader`: opportunistic arbitrage trading when bid/ask crosses fair value.
  - `MoTrader`: momentum-based trading under momentum regimes.

- `market_makers/`
  - `v1.py`: basic market maker implementation with reservation price, spread quoting, inventory-aware sizing, trade processing, and spread updates.
  - `v2.py`: enhanced market maker with additional metrics, order flow imbalance, execution price signaling, and more responsive mid-price/spread updates.
  - `v3.py`: currently empty placeholder for future market maker development.
  - `__init__.py`: package initialization, a `get_mm` factory for market maker versions, logger setup, and the episode runner.

- `episode.py`
  - Main script for running market episodes.
  - Simulates 10,000 time steps per episode with a mixed set of traders and regime changes.
  - Records history, fills, realized PnL, equity, and performance metrics.
  - Exports `data/toxicity_<model>_<run>.csv` from fill-level outcomes.

- `toxict_study.py`
  - Loads generated toxicity data from `data/toxicity_v2_*.csv`.
  - Builds regression and classification pipelines using scikit-learn.
  - Evaluates PnL prediction and toxicity classification with metrics like MSE, R2, and AUC.

- `model_compare.ipynb`
  - Loads `episode_summary.csv`.
  - Compares model performance across metrics such as final PnL, sharpe ratios, inventory behavior, and price drift.

- `tests/test_v2.py`
  - Contains a test case for `MarketMakerV2` behavior.
  - Note: the test currently references a `book_pressure()` method that is not implemented in `MarketMakerV2`.

## How to use

1. Install dependencies, including pandas, numpy, and scikit-learn.
2. Run `episode.py` or import `market_makers.run_episode` to generate episode data.
3. Run `toxict_study.py` to build and evaluate predictive models on generated data.
4. Open `model_compare.ipynb` for exploratory analysis of simulation outcomes.

## Notes

- The simulation is currently seeded for repeatability in `market_makers/__init__.py`.
- `market_makers/v2.py` introduces richer dynamics compared to `v1.py`, including trade-level signals and spread adaptation.
- `data/` contains generated toxicity datasets used by the study script.
- `episode_summary.csv` and `model_compare.ipynb` support analysis and comparison of model versions.

## Future work

- Implement `MarketMakerV3` in `market_makers/v3.py`.
- Add more complete unit tests and fix the existing test stub.
- Extend `toxict_study.py` to support additional model architectures and cross-validation.
- Improve documentation of simulation parameters and regime behavior.
