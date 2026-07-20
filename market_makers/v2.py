import numpy as np
import pandas as pd

"""
Three new changes
1. The mid price will now be decided my exponetial smoothening, in addition to pow 1.5 epanlties for extreme big trades.
2. Inventory pressure will be calculated with increasing penalty for extreme inventory positions, using a power of 1.5.
"""

class MarketMakerV2:
    def __init__(self, price, spread, gamma, alpha, beta):
        self.mid_price = price
        self.spread = spread
        self.cash = 0.0
        self.inventory = 0
        self.history = pd.DataFrame(columns=["mid_price", "spread", "cash",  "inventory", "buy_orders", "sell_orders"])
        self.history.loc[0] = [self.mid_price, self.spread, self.cash, self.inventory, 0, 0]
        self.fills = pd.DataFrame(columns=[
            "t", "trader_type", "regime", "side", "qty", "price", "mid_before",
            "fair_at_fill", "fair_after_1", "realized_pnl_1", "fair_after_5", "realized_pnl_5", 
            "fair_after_20", "realized_pnl_20", 
            "inventory_at_fill", "spread_at_fill", "order_flow_imbalance_at_fill", 
            "execution_signal_at_fill"
        ])
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta

    def quote(self):
        reservation_price = self.mid_price - self.gamma * self.inventory 
        bid = reservation_price - self.spread / 2
        ask = reservation_price + self.spread / 2

        base_size = 5
        inv_limit = 100
        pressure = self.inventory / inv_limit

        bid_size = int(base_size * max(0.0, 1.0 - pressure))
        ask_size = int(base_size * max(0.0, 1.0 + pressure))

        bid_size = min(max(bid_size, 0), 10)
        ask_size = min(max(ask_size, 0), 10)
        return bid, ask, bid_size, ask_size

    def process_trades(self, t, trades, fair_value):
        total_buys = 0
        total_sells = 0
        bid, ask, bid_size, ask_size = self.quote()
        for [(trade, qty), name] in trades:
            if trade == "buy":
                fill_qty = min(qty, ask_size)
                if fill_qty == 0:
                    continue
                self.inventory -= fill_qty
                execution_price = ask
                self.cash += fill_qty * execution_price
                total_buys += fill_qty
                self.fills.loc[len(self.fills)] = [
                    t, name, fair_value.regime.name, trade, fill_qty, execution_price, self.mid_price,
                    fair_value.value, None, None, None, None, None, None, self.inventory, self.spread, self.order_flow_imbalance(), self.execution_price_signal()
                ]
            elif trade == "sell":
                fill_qty = min(qty, bid_size)
                if fill_qty == 0:
                    continue
                self.inventory += fill_qty
                execution_price = bid
                self.cash -= fill_qty * execution_price
                total_sells += fill_qty
                self.fills.loc[len(self.fills)] = [
                    t, name, fair_value.regime.name, trade, fill_qty, execution_price, self.mid_price,
                    fair_value.value, None, None, None, None, None, None, self.inventory, self.spread, self.order_flow_imbalance(), self.execution_price_signal()
                ]
        if t > 1:
            m = self.fills['t'] == t-1
            m_sell = self.fills['side'] == "sell"
            m_buy = self.fills['side'] == "buy"
            self.fills.loc[m, "fair_after_1"] = fair_value.value
            self.fills.loc[m & m_sell, "realized_pnl_1"] = self.fills.loc[m & m_sell, "fair_after_1"] - self.fills.loc[m & m_sell, "price"]
            self.fills.loc[m & m_buy, "realized_pnl_1"] = self.fills.loc[m & m_buy, "price"] - self.fills.loc[m & m_buy, "fair_after_1"]

        if t>5:
            m = self.fills['t'] == t-5
            m_sell = self.fills['side'] == "sell"
            m_buy = self.fills['side'] == "buy"
            self.fills.loc[m, "fair_after_5"] = fair_value.value
            self.fills.loc[m & m_sell, "realized_pnl_5"] = self.fills.loc[m & m_sell, "fair_after_5"] - self.fills.loc[m & m_sell, "price"]
            self.fills.loc[m & m_buy, "realized_pnl_5"] = self.fills.loc[m & m_buy, "price"] - self.fills.loc[m & m_buy, "fair_after_5"]

        if t>20:
            m = self.fills['t'] == t-20
            m_sell = self.fills['side'] == "sell"
            m_buy = self.fills['side'] == "buy"
            self.fills.loc[m, "fair_after_20"] = fair_value.value
            self.fills.loc[m & m_sell, "realized_pnl_20"] = self.fills.loc[m & m_sell, "fair_after_20"] - self.fills.loc[m & m_sell, "price"]
            self.fills.loc[m & m_buy, "realized_pnl_20"] = self.fills.loc[m & m_buy, "price"] - self.fills.loc[m & m_buy, "fair_after_20"]

        self.history.loc[len(self.history)] = [self.mid_price, self.spread, self.cash, self.inventory, total_buys, total_sells]

    def order_flow_imbalance(self):
        if len(self.fills) == 0:
            return 0.0
        T = self.fills['t'].max()
        m = self.fills['t'] >= T-10
        recent_fills = self.fills.loc[m]
        recent_buys = recent_fills.loc[recent_fills['side'] == "buy", 'qty'].sum()
        recent_buys_abs = recent_fills.loc[recent_fills['side'] == "buy", 'qty'].abs().sum()
        recent_sells = recent_fills.loc[recent_fills['side'] == "sell", 'qty'].sum()
        recent_sells_abs = recent_fills.loc[recent_fills['side'] == "sell", 'qty'].abs().sum()
        if recent_buys_abs + recent_sells_abs == 0:
            return 0.0
        return (recent_buys-recent_sells) / (recent_buys_abs + recent_sells_abs)

    def execution_price_signal(self):
        if len(self.fills) == 0:
            return 0.0

        T = self.fills["t"].max()
        recent = self.fills[self.fills["t"] >= T - 10].copy()
        if len(recent) == 0:
            return 0.0

        signed_qty = np.where(recent["side"] == "buy", 1, -1) * recent["qty"]
        decay = np.exp(-0.5 * (T - recent["t"]))
        weights = np.abs(recent["qty"]) ** 1.5 * decay

        denom = weights.sum()
        if denom == 0:
            return 0.0

        return float((np.sign(signed_qty) * weights).sum() / denom)


    def update_spread(self):

        flow_signal = self.order_flow_imbalance()
        execution_signal = self.execution_price_signal()
        max_mid_step = 1.5 # mass move under high vol regime
        mid_step = self.alpha * 0.5 * self.spread * np.tanh(self.beta * (flow_signal + execution_signal))
        self.mid_price += np.clip(mid_step, -max_mid_step, max_mid_step)

        # cap spread to prevent loss of all trading
        self.spread = min(20, 5 + 0.02 * abs(self.inventory)**1.5)


