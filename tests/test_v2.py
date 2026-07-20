import pandas as pd

from market_makers.v2 import MarketMakerV2


def test_book_pressure_handles_series_inputs():
    mm = MarketMakerV2(price=100, spread=1, gamma=0.1, alpha=0.2, beta=0.3)
    mm.fills = pd.DataFrame(
        [
            {
                "t": 10,
                "side": "buy",
                "qty": 2,
                "price": 101,
            },
            {
                "t": 9,
                "side": "sell",
                "qty": 1,
                "price": 99,
            },
        ]
    )

    result = mm.book_pressure()

    assert isinstance(result, float)
    assert result == result
