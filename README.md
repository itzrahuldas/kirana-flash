# ⚡ Kirana-Flash: Hyperlocal Demand Forecasting for Q-Commerce

## 📌 Business Problem
In the world of **Quick Commerce (10-minute delivery)**, inventory placement is the critical differentiator.
*   **Stock-outs** result in immediate lost revenue and customer dissatisfaction.
*   **Overstocking** perishables (Milk, Bread, Vegetables) leads to significant wastage and reduced margins.

Traditional forecasting models operate at a City or Warehouse level. However, Q-Commerce demands **hyperlocal granularity**—knowing not just *how much* to stock, but *precisely where* demand will surge in the next hour.

## 🚀 Solution
**Kirana-Flash** is a specialized demand forecasting engine designed for high-velocity dark stores. It predicts demand for specific SKUs (e.g., Milk, Bread) at an **H3 Hexagon level (Resolution 9)** in hourly buckets.

This enables Dark Store Managers to:
1.  **Optimize Inventory**: Adjust stock levels dynamically based on predicted heatmaps.
2.  **Reduce Wastage**: Lower safety stock for low-demand zones.
3.  **Prevent Stock-outs**: Pre-fetch inventory for high-demand hexagonal zones before peak hours.

## 🛠️ Technical Architecture

### 1. Spatial Indexing with H3
We moved away from traditional Zip Codes or Lat/Long radii.
*   **Why H3?** Uber's Hexagonal Hierarchical Spatial Index allows us to bucket demand into uniform hexagonal cells (~0.1 km² area at Res 9). This handles the "Modifiable Areal Unit Problem" better than square grids and makes neighborhood adjacency calculations efficient.

### 2. Zero-Inflated Demand Modeling (XGBoost + Tweedie)
Q-Commerce data is extremely sparse. For any given Hexagon-Hour-SKU combination, the most common demand value is **0**.
*   Standard regression (MSE/RMSE) biases towards the mean, often predicting "0.01 packets of milk", which is useless.
*   **Solution**: We utilized **XGBoost with Tweedie Objective**. Ideally suited for zero-inflated distributions (Poisson-Gamma compound), it accurately models the probability of *no demand* vs. the *magnitude of demand* when it occurs.

### 3. Feature Engineering
*   **Lag Features**: Demand from T-1h, T-24h to capture daily seasonality.
*   **Temporal Context**: Hour of Day, Day of Week, Is_Holiday (Weekend).
*   **Environmental**: Weather conditions (Rain/Sunny) encoded as categorical features.

## 📊 Dashboard & Visualization
A **Streamlit** dashboard provides actionable insights:
*   **Demand Heatmap**: `pydeck` visualization of H3 hexagons, colored by predicted demand intensity (Green → Red).
*   **Inventory Optimizer**: One-click calculation of **Reorder Points** (Forecast + 10% Safety Stock).

## 📉 Impact
*   **Granularity**: Shifted from Warehouse-level to Neighborhood-level forecasting.
*   **Accuracy**: Tweedie loss improved forecast reliability on sparse data compared to baseline RMSE models.
*   **Actionability**: Managers can visually identify hot-zones in real-time.

## 💻 Tech Stack
*   **Language**: Python 3.9+
*   **ML Core**: `XGBoost`, `Pandas`, `Scikit-Learn`
*   **Spatial**: `H3`, `Pydeck`
*   **App**: `Streamlit`
*   **Data**: `Faker` (Synthetic data generation for simulation)

## 🏃 Run Instructions

1.  **Setup**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Generate Data**:
    ```bash
    python generate_data.py
    ```
3.  **Train Model**:
    ```bash
    python src/models/train.py
    ```
4.  **Launch Dashboard**:
    ```bash
    streamlit run app/main.py
    ```
5.  **Run the Tests**:
    ```bash
    pip install pytest
    pytest
    ```
