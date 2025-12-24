import pandas as pd
from faker import Faker
import h3
import random
import os
from datetime import datetime, timedelta

# Initialize Faker
fake = Faker('en_IN')

# Configuration
NUM_ROWS = 10000
OUTPUT_FILE = 'data/raw_orders.csv'
H3_RESOLUTION = 9

# Bangalore Coordinates (approx center)
LAT_CENTER = 12.9716
LON_CENTER = 77.5946

def generate_data():
    print(f"Generating {NUM_ROWS} rows of dummy data...")
    
    data = []
    
    # Products
    skus = ['Milk', 'Bread', 'Chips']
    
    # Weather
    weather_conditions = ['Rainy', 'Sunny', 'Cloudy']
    
    start_date = datetime.now() - timedelta(days=30)
    
    for _ in range(NUM_ROWS):
        # Generate random timestamp within last 30 days
        time_offset = random.randint(0, 30 * 24 * 60) # minutes
        timestamp = start_date + timedelta(minutes=time_offset)
        
        # Generate random lat/long around Bangalore
        # approx 0.1 degree variation (roughly 10km)
        lat = LAT_CENTER + random.uniform(-0.05, 0.05)
        lon = LON_CENTER + random.uniform(-0.05, 0.05)
        
        # Compute H3 Index
        h3_index = h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
        
        sku_id = random.choice(skus)
        quantity = random.randint(1, 5)
        weather = random.choice(weather_conditions)
        
        # Simple Logic for holiday: Weekend = holiday? Or just random boolean
        is_holiday = timestamp.weekday() >= 5 # Weekend as holiday
        
        data.append({
            'timestamp': timestamp,
            'lat': lat,
            'long': lon,
            'sku_id': sku_id,
            'quantity': quantity,
            'weather_condition': weather,
            'is_holiday': is_holiday,
            'h3_index': h3_index
        })
        
    df = pd.DataFrame(data)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Data saved to {OUTPUT_FILE}")
    print(df.head())

if __name__ == "__main__":
    generate_data()
