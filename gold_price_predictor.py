

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.ensemble import RandomForestRegressor # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score # type: ignore
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("  GOLD PRICE PREDICTION APPLICATION")
print("  Using Random Forest Machine Learning Algorithm")
print("  Data Source: Kaggle")
print("="*70)

# ============================================================================
# STEP 1: LOAD DATASET
# ============================================================================
print("\n[STEP 1] Loading dataset...")
try:
    df = pd.read_csv('Gold_Price.csv')
    print(f"✓ Dataset loaded successfully!")
    print(f"  - Total records: {len(df)}")
    print(f"  - Total features: {len(df.columns)}")
    # Sort by date (oldest to newest) for proper time series
    df = df.sort_values('Date').reset_index(drop=True)
    print(f"  - Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    exit(1)

# ============================================================================
# STEP 2: DATA EXPLORATION
# ============================================================================
print("\n[STEP 2] Exploring dataset...")
print(f"  - Target variable: Price (Gold Price)")
print(f"  - Missing values: {df.isnull().sum().sum()}")
print(f"  - Gold price range: ${df['Price'].min():,.2f} - ${df['Price'].max():,.2f}")
print(f"  - Average gold price: ${df['Price'].mean():,.2f}")

# ============================================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================================
print("\n[STEP 3] Engineering features for prediction...")

# Create a copy for feature engineering
df_fe = df.copy()

# Create lag features (previous days) - TRUE prediction using only past data
df_fe['Price_Lag1'] = df_fe['Price'].shift(1)
df_fe['Price_Lag2'] = df_fe['Price'].shift(2)
df_fe['Price_Lag3'] = df_fe['Price'].shift(3)
df_fe['Price_Lag7'] = df_fe['Price'].shift(7)

# Moving averages (using past data only)
df_fe['MA_7'] = df_fe['Price'].shift(1).rolling(window=7).mean()
df_fe['MA_30'] = df_fe['Price'].shift(1).rolling(window=30).mean()

# Past volatility
df_fe['Volatility_7'] = df_fe['Price'].shift(1).rolling(window=7).std()

# Price momentum
df_fe['Momentum_3'] = df_fe['Price_Lag1'] - df_fe['Price_Lag3']
df_fe['Momentum_7'] = df_fe['Price_Lag1'] - df_fe['Price_Lag7']

# Remove rows with NaN values
df_fe = df_fe.dropna()

print(f"  - Records after feature engineering: {len(df_fe)}")

# Select features for model (ONLY past data, no same-day features)
feature_columns = [
    'Price_Lag1', 'Price_Lag2', 'Price_Lag3', 'Price_Lag7',  # Past prices
    'MA_7', 'MA_30',  # Moving averages
    'Volatility_7',  # Volatility
    'Momentum_3', 'Momentum_7'  # Momentum
]

available_features = [col for col in feature_columns if col in df_fe.columns]
print(f"  - Selected {len(available_features)} features:")
for i, feat in enumerate(available_features, 1):
    print(f"    {i}. {feat}")

X = df_fe[available_features].values
y = df_fe['Price'].values

print(f"\n  - Feature matrix shape: {X.shape}")
print(f"  - Target vector shape: {y.shape}")

# ============================================================================
# STEP 4: DATA PREPROCESSING
# ============================================================================
print("\n[STEP 4] Preprocessing data...")

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True  # Mix data for better prediction
)

print(f"  - Training set size: {len(X_train)} samples")
print(f"  - Testing set size: {len(X_test)} samples")

# Normalize features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"  ✓ Features normalized using StandardScaler")

# ============================================================================
# STEP 5: MODEL TRAINING
# ============================================================================
print("\n[STEP 5] Training Random Forest model...")
print("  - Algorithm: Random Forest Regressor")
print("  - Hyperparameters:")
print("    • n_estimators: 100 (number of trees)")
print("    • max_depth: 12")
print("    • min_samples_split: 10")
print("    • min_samples_leaf: 5")
print("    • random_state: 42")

# Initialize and train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

model.fit(X_train_scaled, y_train)
print("  ✓ Model training completed!")

# ============================================================================
# STEP 6: MODEL EVALUATION
# ============================================================================
print("\n[STEP 6] Evaluating model performance...")

# Make predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Calculate metrics
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("\n  TRAINING SET PERFORMANCE:")
print(f"    • R² Score: {train_r2:.4f}")
print(f"    • RMSE: ${train_rmse:,.2f}")
print(f"    • MAE: ${train_mae:,.2f}")

print("\n  TESTING SET PERFORMANCE:")
print(f"    • R² Score: {test_r2:.4f}")
print(f"    • RMSE: ${test_rmse:,.2f}")
print(f"    • MAE: ${test_mae:,.2f}")

# Calculate accuracy percentage
accuracy_pct = max(0, (1 - (test_mae / y_test.mean())) * 100)
print(f"    • Accuracy: {accuracy_pct:.2f}%")

# ============================================================================
# STEP 7: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[STEP 7] Analyzing feature importance...")

feature_importance = pd.DataFrame({
    'Feature': available_features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n  TOP 5 MOST IMPORTANT FEATURES:")
for i, row in feature_importance.head(5).iterrows():
    print(f"    {row['Feature']:20s} : {row['Importance']:.4f}")

# ============================================================================
# STEP 8: PREDICTIONS AND VISUALIZATION
# ============================================================================
print("\n[STEP 8] Generating predictions and visualizations...")

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Gold Price Prediction Results - Random Forest Model', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted (Test Set)
axes[0, 0].scatter(y_test, y_test_pred, alpha=0.6, color='gold', edgecolor='black')
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Actual Price ($)', fontsize=10)
axes[0, 0].set_ylabel('Predicted Price ($)', fontsize=10)
axes[0, 0].set_title('Actual vs Predicted Gold Prices (Test Set)', fontsize=12)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].text(0.05, 0.95, f'R² = {test_r2:.4f}\nAccuracy = {accuracy_pct:.2f}%', 
                transform=axes[0, 0].transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Time Series Comparison
test_indices = range(len(y_test))
axes[0, 1].plot(test_indices, y_test, label='Actual Price', color='darkgreen', linewidth=2)
axes[0, 1].plot(test_indices, y_test_pred, label='Predicted Price', color='darkorange', linewidth=2, alpha=0.8)
axes[0, 1].set_xlabel('Time Period', fontsize=10)
axes[0, 1].set_ylabel('Gold Price ($)', fontsize=10)
axes[0, 1].set_title('Actual vs Predicted Prices Over Time', fontsize=12)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Prediction Error Distribution
errors = y_test - y_test_pred
axes[1, 0].hist(errors, bins=50, color='purple', alpha=0.7, edgecolor='black')
axes[1, 0].set_xlabel('Prediction Error ($)', fontsize=10)
axes[1, 0].set_ylabel('Frequency', fontsize=10)
axes[1, 0].set_title('Distribution of Prediction Errors', fontsize=12)
axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].text(0.05, 0.95, f'Mean Error = ${errors.mean():,.2f}\nStd = ${errors.std():,.2f}', 
                transform=axes[1, 0].transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 4: Feature Importance
colors = plt.cm.YlOrBr(np.linspace(0.4, 0.9, len(feature_importance)))
axes[1, 1].barh(feature_importance['Feature'], feature_importance['Importance'], color=colors)
axes[1, 1].set_xlabel('Importance Score', fontsize=10)
axes[1, 1].set_title('Feature Importances', fontsize=12)
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('gold_price_prediction_results.png', dpi=300, bbox_inches='tight')
print("  ✓ Visualization saved as 'gold_price_prediction_results.png'")

# ============================================================================
# STEP 9: SAMPLE PREDICTIONS
# ============================================================================
print("\n[STEP 9] Showing sample predictions...")
print("\n  SAMPLE PREDICTIONS (Last 10 test cases):")
print("  " + "-"*75)
print(f"  {'Actual Price':>20} | {'Predicted Price':>20} | {'Error':>20}")
print("  " + "-"*75)

for i in range(max(0, len(y_test)-10), len(y_test)):
    error = y_test[i] - y_test_pred[i]
    error_pct = (error / y_test[i]) * 100
    print(f"  ${y_test[i]:>19,.2f} | ${y_test_pred[i]:>19,.2f} | ${error:>12,.2f} ({error_pct:>5.2f}%)")

print("  " + "-"*75)

# ============================================================================
# STEP 10: MODEL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("  MODEL SUMMARY")
print("="*70)
print(f"  Dataset: Kaggle Gold Price Dataset (2014-2026)")
print(f"  Total Data Points: {len(df)} records over 12 years")
print(f"  Algorithm: Random Forest Regressor")
print(f"  Training Accuracy (R²): {train_r2:.4f} ({train_r2*100:.2f}%)")
print(f"  Testing Accuracy (R²): {test_r2:.4f} ({test_r2*100:.2f}%)")
print(f"  Average Prediction Error: ${test_mae:,.2f}")
print(f"  Prediction Accuracy: {accuracy_pct:.2f}%")
print(f"  Model Status: {'✓ Ready for deployment' if test_r2 > 0.70 else '⚠ Needs improvement'}")
print("="*70)

print("\n✓ Application completed successfully!")
print("  Check 'gold_price_prediction_results.png' for visualizations")
print("\n")
