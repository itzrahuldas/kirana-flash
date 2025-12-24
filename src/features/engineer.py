import pandas as pd
import numpy as np
import os

def load_and_process_data(input_file='data/raw_orders.csv', df=None):
    if df is None:
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"{input_file} not found. Please run generate_data.py first.")
        df = pd.read_csv(input_file)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Floor to hour
    df['timestamp_hour'] = df['timestamp'].dt.floor('H')
    
    # Aggregate demand
    # We group by relevant columns to keep them as features.
    # Note: If multiple orders happen in the same hour/h3/sku/weather, we sum quantity.
    # If different weather/holidays conflicting? (Unlikely for same hour/loc, but we group by them to be safe)
    group_cols = ['timestamp_hour', 'h3_index', 'sku_id', 'weather_condition', 'is_holiday']
    daily_demand = df.groupby(group_cols)['quantity'].sum().reset_index()
    daily_demand.rename(columns={'quantity': 'demand'}, inplace=True)
    
    # Sort for lag creation
    daily_demand.sort_values(by=['h3_index', 'sku_id', 'timestamp_hour'], inplace=True)
    
    # Lag Features
    # Lag 1 hour
    daily_demand['demand_lag_1h'] = daily_demand.groupby(['h3_index', 'sku_id'])['demand'].shift(1)
    
    # Lag 24 hours (24 rows back? Only works if dense. We should probably reindex or merge)
    # Simple approach: Create a copy, add 24h to timestamp, merge back.
    df_lag24 = daily_demand[['timestamp_hour', 'h3_index', 'sku_id', 'demand']].copy()
    df_lag24['timestamp_hour'] = df_lag24['timestamp_hour'] + pd.Timedelta(hours=24)
    df_lag24.rename(columns={'demand': 'demand_lag_24h'}, inplace=True)
    
    final_df = pd.merge(daily_demand, df_lag24, on=['timestamp_hour', 'h3_index', 'sku_id'], how='left')
    
    # Fill NAs for lags (0 or mean? 0 implies no demand recorded previously)
    final_df['demand_lag_1h'] = final_df['demand_lag_1h'].fillna(0)
    final_df['demand_lag_24h'] = final_df['demand_lag_24h'].fillna(0)
    
    # Encode Categoricals
    # Weather
    final_df = pd.get_dummies(final_df, columns=['weather_condition'], prefix='weather')
    # SKU
    final_df = pd.get_dummies(final_df, columns=['sku_id'], prefix='sku')
    
    # Holiday (already bool, convert to int)
    final_df['is_holiday'] = final_df['is_holiday'].astype(int)
    
    return final_df

if __name__ == "__main__":
    df = load_and_process_data()
    print("Features Engineered.")
    print(df.head())
    # You might want to save this intermediate file too
    df.to_csv('data/processed_features.csv', index=False)
