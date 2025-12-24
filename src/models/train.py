import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import sys
import os

# Add src to path to import engineer if needed, but we can just import from features.engineer if package structure is correct
# Or just load the csv created by engineer.py if we run them sequentially.
# Let's import the function to ensures we get fresh data.
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from src.features.engineer import load_and_process_data

def train_model():
    print("Loading data...")
    # Check if processed exists, else generate
    if os.path.exists('data/processed_features.csv'):
        df = pd.read_csv('data/processed_features.csv')
    else:
        df = load_and_process_data()
        
    # Drop non-feature columns
    # target = 'demand'
    # features = everything else except timestamp_hour, h3_index? h3_index is categorical string.
    # XGBoost handles categories? Or we need to encode H3?
    # H3 is high cardinality. Target encoding or label encoding is better. 
    # For now, let's just drop H3 and Timestamp for the simple model, 
    # OR Label Encode H3. PROMPT didn't specify, but H3 is key.
    # Let's Label Encode H3.
    
    df['h3_int'] = df['h3_index'].astype('category').cat.codes
    
    features = [c for c in df.columns if c not in ['demand', 'timestamp_hour', 'h3_index', 'h3_int']]
    # Include h3_int
    features.append('h3_int')
    
    X = df[features]
    y = df['demand']
    
    # Split
    # Time-based split is better, but random is easier for 'dummy' task. user didn't specify.
    # Let's do random.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training on {X_train.shape[0]} samples, Testing on {X_test.shape[0]} samples.")
    
    # Train
    model = xgb.XGBRegressor(
        objective='reg:tweedie',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    
    print(f"Model Training Completed.")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    
    # Save
    model.get_booster().save_model('src/models/model.json')
    print("Model saved to src/models/model.json")

if __name__ == "__main__":
    train_model()
