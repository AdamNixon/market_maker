from market import Regime, FairPrice
from traders import RanTrader, SemiRanTrader, InfoTrader, ArbTrader, MoTrader
import pandas as pd
import random
import logging
import sys

MASTER_SEED = 42
random.seed(MASTER_SEED)

TRAIN_SEEDS = random.sample(range(1_000_000), 20)
VAL_SEEDS = random.sample(range(1_000_000), 10)
TEST_SEEDS = random.sample(range(1_000_000), 100)
SUM_NO = 0

logger = logging.getLogger("market_maker")
logger.setLevel(logging.INFO)
logger.propagate = False


def get_mm(name: str, **kwargs):
    if name == "v1":
        from market_makers.v1 import MarketMakerV1 as V1
        return V1(100.0, spread=0.5, gamma=0.05, alpha=0.05, beta=0.05)
    elif name == "v2":
        from market_makers.v2 import MarketMakerV2 as V2
        return V2(100.0, spread=0.5, gamma=0.05, alpha=1.0, beta=0.5)
        return MarketMaker(**kwargs)
    else:
        raise ValueError(f"Unknown market maker name: {name}")

if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    )

    file_handler = logging.FileHandler("app.log")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

def run_episode(mm_name):

    mm = get_mm(mm_name)
    trades_df = pd.DataFrame(columns=["true_price", "price_drift"])

    regimes = [
        Regime(
            name="informed_heavy",
            vol_scale=2.0,
            p_info=0.60,
            p_random=0.20,
            p_momentum=0.05
        ),
        Regime(
            name="normal",
            vol_scale=1.0,
            p_info=0.15,
            p_random=0.40,
            p_momentum=0.05
        ),
        Regime(
            name="high_vol",
            vol_scale=3.0,
            p_info=0.15,
            p_random=0.40,
            p_momentum=0.05
        ),
        Regime(
            name="momentum",
            vol_scale=1.0,
            p_info=0.05,
            p_random=0.15,
            p_momentum=0.60
        )
    ]
    regime_dist = [50, 20, 15, 15]
    regime = random.choices(population=regimes, weights=regime_dist)[0]
    fair_value = FairPrice(100.0, regime)
    traders = [
        SemiRanTrader(fair_value, regime, 1), SemiRanTrader(fair_value, regime, 2), ArbTrader(fair_value, regime, 3), 
        InfoTrader(fair_value, regime, 3), MoTrader(fair_value, regime, 4)
        ]
    trader_metadata = [trader.name for trader in traders]

    for t in range(10_000):

        bid, ask, bid_size, ask_size = mm.quote()
        #print(f"bid: {bid}, ask: {ask}, fair: {fair_value.value}")
        trades = [[trader.trade(bid, ask), trader.name] for trader in traders]
        random.shuffle(trades)
        mm.process_trades(t, trades, fair_value)
        mm.update_spread()

        trades_df.loc[t] = [fair_value.value, fair_value.value - mm.mid_price]
        fair_value.update()

        if random.random() < 0.001:
            regime = random.choices(population=regimes, weights=regime_dist)[0]
            for trader in traders:
                trader.regime = regime
                fair_value.regime = regime

    trades_df["future_price_1"] = trades_df["true_price"].shift(-1)
    trades_df["future_price_5"] = trades_df["true_price"].shift(-5)
    trades_df["future_price_20"] = trades_df["true_price"].shift(-20)

    toxicity_df =mm.fills[[
        "realized_pnl_5",
        "inventory_at_fill",
        "spread_at_fill",
        "order_flow_imbalance_at_fill",
        "execution_signal_at_fill",
        "regime",
        "qty",
        "side"
    ]]
    toxicity_df.to_csv(f"data/toxicity_{mm_name}_{SUM_NO}.csv", index=False)

    # logging.info(f"Final mid price: {mm.mid_price}, Final spread: {mm.spread}, Final cash: {mm.cash}, Final inventory: {mm.inventory}")
    initial_capital = 100000
    mm.history['equity'] = (
        initial_capital
        + mm.history['cash']
        + mm.history['inventory'] * mm.history['mid_price'] 
    )
    mm.history['true_equity'] = (
        initial_capital
        + mm.history['cash']
        + mm.history['inventory'] * trades_df['true_price'] 
    )
    mm.history['pnl'] = mm.history['equity'].diff()
    mm.history['pnl(%)'] = mm.history['equity'].pct_change()
    mm.history['tpnl'] = mm.history['true_equity'].diff()
    mm.history['tpnl(%)'] = mm.history['true_equity'].pct_change()
    window = 30
    mm.history['rolling_sharpe'] = (
        mm.history['pnl(%)'].rolling(window).mean()
        / mm.history['pnl(%)'].rolling(window).std()
    )
    mm.history['true_rolling_sharpe'] = (
        mm.history['tpnl(%)'].rolling(window).mean()
        / mm.history['tpnl(%)'].rolling(window).std()
    )


    # # print(f"largest spread: {mm.history['spread'].max()},   smallest spread: {mm.history['spread'].min()}")
    # print(f"max cash: {mm.history['cash'].max()},   min: {mm.history['cash'].min()}")
    # print(f"max invent: {mm.history['inventory'].max()},    min: {mm.history['inventory'].min()},    std: {mm.history['inventory'].std()}")
    # print(f"price diff avg: {trades_df['price_drift'].mean()},     std: {trades_df['price_drift'].std()}")
    # print(f"avg sharp: {mm.history['rolling_sharpe'].mean()},   true avg sharp: {mm.history['true_rolling_sharpe'].mean()}")
    # print(f"averse_1: {mm.fills["realized_pnl_1"].mean()}//{mm.fills["realized_pnl_1"].std()}    5: {mm.fills["realized_pnl_5"].mean()}//{mm.fills["realized_pnl_5"].std()}    20: {mm.fills["realized_pnl_20"].mean()}//{mm.fills["realized_pnl_20"].std()}")

    # print(mm.fills.groupby("trader_type")[[
    #     "qty",
    #     "realized_pnl_1",
    #     "realized_pnl_5",
    #     "realized_pnl_20"
    # ]].mean())
    # print(mm.fills.groupby(["regime", "trader_type"])[
    #     ["qty", "realized_pnl_1", "realized_pnl_5", "realized_pnl_20"]
    # ].mean())

    logger.info(f"{mm_name} Simulation {SUM_NO}:")
    logger.info(f"True Sharpe: {mm.history['true_rolling_sharpe'].mean()}")
    logger.info(f"Final true PnL: {mm.history['true_equity'].dropna().iloc[-1]  - initial_capital}")
    logger.info("max abs inventory: " + str(abs(mm.history['inventory']).max()))
    logger.info(f"inventory std: {mm.history['inventory'].std()}")
    logger.info(f"avg price drift: {trades_df['price_drift'].mean()}, std: {trades_df['price_drift'].std()}")
    logger.info(f"fill counts by trader type: {mm.fills.groupby('trader_type')['qty'].sum().to_dict()}")
    logger.info(f"realized pnl_5 by trader type: {mm.fills.groupby('trader_type')['realized_pnl_5'].mean().to_dict()})")
    logger.info(f"realized pnl_5 by regime: {mm.fills.groupby('regime')['realized_pnl_5'].mean().to_dict()}")

    return {
        "model": mm_name,
        "seed": seed,
        "final_true_pnl": mm.history["true_equity"].dropna().iloc[-1] - initial_capital,
        "true_sharpe": mm.history["true_rolling_sharpe"].mean(),
        "max_abs_inventory": abs(mm.history["inventory"]).max(),
        "inventory_std": mm.history["inventory"].std(),
        "price_drift_mean": trades_df["price_drift"].mean(),
        "price_drift_std": trades_df["price_drift"].std(),
        "fill_count": len(mm.fills),
    }

if __name__ == "__main__":

    logger.info("Episode simulation started.")
    SUM_NO = 0
    for seed in TRAIN_SEEDS:
        #random.seed(seed)
        SUM_NO += 1
        #run_episode("v2")

    for seed in VAL_SEEDS:
        random.seed(seed)
        SUM_NO += 1
        run_episode("v2")

    
    # episode_rows = []
    # for model in ["v1", "v2"]:
    #     SUM_NO = 0
    #     for seed in VAL_SEEDS:
    #         random.seed(seed)
    #         SUM_NO += 1
    #         episode_rows.append(run_episode(model))
    # pd.DataFrame(episode_rows).to_csv("episode_summary.csv", index=False)

    # for seed in TEST_SEEDS:
    #     random.seed(seed)
    #     run_episode()