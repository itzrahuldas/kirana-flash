import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import h3
import pydeck as pdk
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from src.features.engineer import load_and_process_data

# Page Config
st.set_page_config(page_title="Kirana-Flash", layout="wide")

@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model('src/models/model.json')
    return model

@st.cache_data
def load_data():
    # Load processed features to get historical/validation data
    # We might need raw data for mapping if processed lacks Lat/Lon centers.
    # Engineer script agg by H3, so we need to map H3 to Lat/Lon for pydeck.
    
    # Let's load processed features for prediction
    if os.path.exists('data/processed_features.csv'):
        df = pd.read_csv('data/processed_features.csv')
    else:
        # Fallback
        df = load_and_process_data()
        
    df['timestamp_hour'] = pd.to_datetime(df['timestamp_hour'])
    return df

def get_h3_hex_df(df):
    # Get unique H3 and their average/total demand for the selected period
    # To map, we need lat/lon of the hex
    hex_data = df.groupby('h3_index')['demand'].sum().reset_index()
    return hex_data

# Load
model = load_model()
df = load_data()

# Sidebar
st.sidebar.title("Kirana-Flash ⚡")
st.sidebar.header("Settings")

# City Selection (Just Dummy for now, filtered by existing data)
cities = ["Bangalore"]
selected_city = st.sidebar.selectbox("Select City", cities)

# SKU Selection
skus = df['sku_id'].unique() if 'sku_id' in df.columns else ['sku_Milk', 'sku_Bread', 'sku_Chips'] # Encoding in Engineer might have changed cols
# Check columns. engineer.py does: pd.get_dummies(..., prefix='sku')
# So columns are like sku_Milk, sku_Bread.
# We need to reverse this for selection or handle it. 
# Better: User engineer.py kept the original columns? 
# Looking at engineer.py: `final_df = pd.get_dummies(final_df, columns=['sku_id'], prefix='sku')`
# It DROPS the original `sku_id` column by default. 
# workaround: We can infer SKU from the column name that is 1. 
# Or, for this demo, let's just pick based on available columns.
sku_cols = [c for c in df.columns if c.startswith('sku_')]
sku_names = [c.replace('sku_', '') for c in sku_cols]
selected_sku_name = st.sidebar.selectbox("Select SKU", sku_names)

# Filter by SKU
# We need to filter the rows where sku_{name} == 1
selected_sku_col = f"sku_{selected_sku_name}"
df_sku = df[df[selected_sku_col] == 1].copy()

# H3 Selection
# Optional: Select an area/H3? Or show aggregate?
# "Sidebar: Select City/Area" -> Let's list H3 indices or "Area 1", "Area 2"
unique_h3 = df_sku['h3_index'].unique()
selected_h3 = st.sidebar.selectbox("Select Area (H3 Index)", unique_h3)

# Filter by H3
df_area = df_sku[df_sku['h3_index'] == selected_h3].copy()
df_area.sort_values('timestamp_hour', inplace=True)

# Main Logic: "Predicted vs Actual Demand" for next 24 hours.
# We will simulate this by picking the LAST 24 hours available in the data as "Next 24h"
last_time = df_area['timestamp_hour'].max()
start_time = last_time - pd.Timedelta(hours=24)
df_display = df_area[df_area['timestamp_hour'] > start_time].copy()

# Generate Predictions
# We need to prep features. 
# Features used in training: everything except [demand, timestamp_hour, h3_index, h3_int] + h3_int
# And we need to ensure columns match.
# Ref from train.py: features = [c for c in df.columns if c not in ['demand', 'timestamp_hour', 'h3_index', 'h3_int']] + ['h3_int']
# We need to recreate `h3_int`.
df_display['h3_int'] = df_display['h3_index'].astype('category').cat.codes # WARNING: Codes might differ from training if category set differs.
# Ideally we should load the encoder. For this hackathon scope, we assume consistency or just run with it.
# To be safe, if we trained on full data, the codes are consistent provided we process full data same way.
# But `cat.codes` on a subset (df_display) will be WRONG.
# We must use the `df` (full) to get codes, then filter.
df['h3_int'] = df['h3_index'].astype('category').cat.codes
# Re-filter
df_display = df[(df['timestamp_hour'] > start_time) & (df['h3_index'] == selected_h3) & (df[selected_sku_col] == 1)].copy()

features = [c for c in df_display.columns if c not in ['demand', 'timestamp_hour', 'h3_index', 'h3_int']]
features.append('h3_int')

# Reorder columns to match model (XGBoost is sensitive to column order/names)
# We can't easily know train column order without saving it. 
# We'll pass DMatrix with feature names?
# XGBoost Booster inference expects DMatrix.
dtest = xgb.DMatrix(df_display[features], feature_names=features) 

# PREDICT
preds = model.predict(dtest)
df_display['Predicted Demand'] = preds
df_display.rename(columns={'demand': 'Actual Demand'}, inplace=True)

# Layout
st.title(f"Demand Forecast: {selected_sku_name}")
st.subheader(f"Area: {selected_city} - {selected_h3}")

# Key Metrics
total_pred = df_display['Predicted Demand'].sum()
reorder_point = total_pred * 1.10

col1, col2 = st.columns(2)
with col1:
    st.metric("Total Predicted 24h Demand", f"{total_pred:.0f} units")
with col2:
    if st.button("Optimize Inventory 📦"):
        st.success(f"Suggested Reorder Point: {reorder_point:.0f} units (incl. 10% Safety Stock)")
        st.caption("Calculation: Forecast + 10% Safety Stock")

# Chart
st.subheader("Predicted vs Actual Demand (Last 24h Simulation)")
st.line_chart(df_display[['timestamp_hour', 'Actual Demand', 'Predicted Demand']].set_index('timestamp_hour'))

# Map
st.subheader("Demand Heatmap (All Areas)")
# Show map of ALL H3 in the city (for the same time window average)
df_map_source = df[(df['timestamp_hour'] > start_time) & (df[selected_sku_col] == 1)].copy()
map_data = df_map_source.groupby('h3_index')['demand'].sum().reset_index()

# Convert H3 to Polygon for Pydeck
def h3_to_polygon(h3_idx):
    # Returns [ [lat, lon], [lat, lon], ... ]
    boundary = h3.cell_to_boundary(h3_idx) # Returns tuples (lat, lon)
    # Pydeck expects [[lon, lat], ...]
    return [[p[1], p[0]] for p in boundary]

map_data['geometry'] = map_data['h3_index'].apply(h3_to_polygon)

# Color scale
max_demand = map_data['demand'].max() if not map_data.empty else 1
def get_color(d):
    # simple red (high) to green (low)? 
    # Actually Green (Low) -> Red (High)
    norm = d / max_demand
    
    # R: 255 * norm, G: 255 * (1-norm)
    return [255 * norm, 255 * (1 - norm), 0, 160]

map_data['fill_color'] = map_data['demand'].apply(get_color)

layer = pdk.Layer(
    "PolygonLayer",
    map_data,
    get_polygon="geometry",
    get_fill_color="fill_color",
    get_line_color=[255, 255, 255],
    line_width_min_pixels=1,
    pickable=True,
    auto_highlight=True,
)

# Set view state
center_h3 = selected_h3
center_lat, center_lon = h3.cell_to_latlng(center_h3)

view_state = pdk.ViewState(
    latitude=center_lat,
    longitude=center_lon,
    zoom=11,
    pitch=0,
)

r = pdk.Deck(
    layers=[layer],
    initial_view_state=view_state,
    tooltip={"text": "H3: {h3_index}\nDemand: {demand}"}
)

st.pydeck_chart(r)
