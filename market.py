import random

class FairPrice:
    def __init__(self, initial_value, regime):
        self.value = initial_value
        self.regime = regime
        self.future = [random.randint(-5, 5) for n in range(5)]
    
    @property
    def next(self):
        return self.future[0]

    def update(self):
        nxt = self.future.pop(0)
        self.future.append( random.randint(-5, 5))
        self.value += nxt * 0.1 * self.regime.vol_scale

class Regime:
    def __init__(self, name, vol_scale, p_info, p_random, p_momentum):
        self.name = name
        self.vol_scale = vol_scale
        self.p_info = p_info
        self.p_random = p_random
        self.p_momentum = p_momentum