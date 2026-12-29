import pandas as pd

from src.features.engineer import load_and_process_data


def test_orders_in_the_same_hour_are_added_up():
    orders = pd.DataFrame({
        'timestamp': ['2026-01-05 10:05', '2026-01-05 10:50', '2026-01-05 11:10'],
        'h3_index': ['8960145b4bbffff'] * 3,
        'sku_id': ['Milk'] * 3,
        'weather_condition': ['Sunny'] * 3,
        'is_holiday': [False] * 3,
        'quantity': [2, 3, 4],
    })

    features = load_and_process_data(df=orders)

    assert features['timestamp_hour'].tolist() == [
        pd.Timestamp('2026-01-05 10:00'),
        pd.Timestamp('2026-01-05 11:00'),
    ]
    assert features['demand'].tolist() == [5, 4]
    assert features['demand_lag_1h'].tolist() == [0, 5]
