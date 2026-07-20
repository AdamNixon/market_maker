import random
import numpy as np

def trade_probability(edge, scale=3.0):
    # Returns a probability of trading based on the edge and a scale parameter.
    return np.exp(-abs(edge) / scale)

class RanTrader:
    def __init__(self, fair_price, regime, id = None):
        self.fair_price = fair_price
        self.regime = regime
        self.id = id
        self.name = "RanTrader"

    def trade(self, bid, ask):
        action = random.randint(0, 2)
        act = ["buy", "sell", "hold"][action]
        qty = random.choices(
            population=[1, 2, 3, 4, 5],
            weights=[50, 25, 15, 7, 3],
            k=1
        )[0]
        return act, qty
    
class SemiRanTrader:
    def __init__(self, fair_price, regime, id = None):
        self.fair_price = fair_price
        self.regime = regime
        self.id = id
        self.name = "SemiRanTrader"

    def trade(self, bid, ask):
        options = ["hold"]
        edge = abs(self.fair_price.value - bid)
        if random.random() < trade_probability(edge):
            options.append("buy")
        edge = abs(ask - self.fair_price.value)
        if random.random() < trade_probability(edge):
            options.append("sell")
        action = random.randint(0, len(options)-1)
        act = options[action]
        qty = random.choices(
            population=[1, 2, 3, 4, 5],
            weights=[50, 25, 15, 7, 3],
            k=1
        )[0]
        return act, qty
        

    
class InfoTrader:
    def __init__(self, fair_price, regime, id = None):
        self.fair_price = fair_price
        self.regime = regime
        self.id = id
        self.name = "InfoTrader"

    def trade(self, bid, ask):
        if random.random() < self.regime.p_info:
            expected_fair = self.fair_price.value + sum(self.fair_price.future) * 0.1 * self.regime.vol_scale

            if expected_fair > ask:
                return "buy", int(expected_fair - ask)
            elif expected_fair < bid:
                return "sell", int(bid - expected_fair)
        return "hold", 0


class ArbTrader:
    def __init__(self, fair_price, regime, id = None):
        self.fair_price = fair_price
        self.regime = regime
        self.id = id
        self.name = "ArbTrader"

    def trade(self, bid, ask):
        # only trade 25% of the time
        if random.randint(0,3) == 0:
            edge = bid - self.fair_price.value
            if edge > 0:
                qty = min(max(int(edge), 1), 5)
                return "sell", qty
            edge = self.fair_price.value - ask
            if edge > 0:
                qty = min(max(int(edge), 1), 5)
                return "buy", qty
        return "hold", 0
        
class MoTrader:
    def __init__(self, fair_price, regime, id = None):
        self.fair_price = fair_price
        self.regime = regime
        self.price_hist = None
        self.momentum = 0
        self.id = id
        self.name = "MoTrader"


    def trade(self, bid, ask):
        if random.random() > self.regime.p_momentum:
            return "hold", 0
        mid = (bid + ask) / 2
        if self.price_hist is None:
            self.price_hist = mid
            return "hold", 0
        

        if self.price_hist < mid:
            self.price_hist = mid
            self.momentum = max(self.momentum, -1)
            self.momentum += 1

            return "buy", max(0, min(abs(self.momentum) - 1, 5))
        elif self.price_hist > mid:
            self.price_hist = mid
            self.momentum = min(self.momentum, 1)
            self.momentum -= 1
            return "sell", max(0, min(abs(self.momentum)-1, 5))       

        self.price_hist = mid
        return "hold", 0