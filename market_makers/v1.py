import pandas as pd

class MarketMakerV1:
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
            "fair_after_20", "realized_pnl_20"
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
                self.inventory -= fill_qty
                execution_price = ask
                self.cash += fill_qty * execution_price
                total_buys += fill_qty
                self.fills.loc[len(self.fills)] = [
                    t, name, fair_value.regime.name, trade, fill_qty, execution_price, self.mid_price,
                    fair_value.value, None, None, None, None, None, None
                ]
            elif trade == "sell":
                fill_qty = min(qty, bid_size)
                self.inventory += fill_qty
                execution_price = bid
                self.cash -= fill_qty * execution_price
                total_sells += fill_qty
                self.fills.loc[len(self.fills)] = [
                    t, name, fair_value.regime.name, trade, fill_qty, execution_price, self.mid_price,
                    fair_value.value, None, None, None, None, None, None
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

    def update_spread(self):
        recent_trades = self.history.tail(10)
        buy_orders = recent_trades["buy_orders"].sum()
        sell_orders = recent_trades["sell_orders"].sum()
        inbalance = self.beta * (buy_orders-sell_orders) 
        max_step = 0.1
        mid_update = max(min(inbalance, max_step), -max_step)
        self.mid_price += self.alpha * mid_update

        vol = self.history['mid_price'].pct_change().rolling(50).std().iloc[-1] if len(self.history['mid_price'])>50 else 5
        self.spread = 5 + 0.1 * vol


