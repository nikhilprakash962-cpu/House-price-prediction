import pandas as pd
import numpy as np
import pickle
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

print(" Starting ML Pipeline — Comparing 2 Regression Models...")

# ─── 1. LOAD DATA ───────────────────────────────────────────────
df = pd.read_csv('train.csv')
print(f" Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

raw_shape = df.shape

# ─── 2. DATA CLEANING ───────────────────────────────────────────
high_missing = ['PoolQC','MiscFeature','Alley','Fence','FireplaceQu','MasVnrType']
df.drop(columns=high_missing, inplace=True)

num_cols = df.select_dtypes(include='number').columns
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print(f" Cleaning done. Remaining nulls: {df.isnull().sum().sum()}")

cleaning_steps = [
    {"step": "Drop high-missing columns", "detail": f"Removed {len(high_missing)} columns with >40% missing values"},
    {"step": "Fill numeric nulls",        "detail": "Replaced NaN in numeric columns with median"},
    {"step": "Fill categorical nulls",    "detail": "Replaced NaN in text columns with most frequent value"},
    {"step": "Result",                    "detail": f"Cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns"}
]

# ─── 3. FEATURE ENGINEERING ─────────────────────────────────────
df['HouseAge'] = 2024 - df['YearBuilt']
df['RemodAge'] = 2024 - df['YearRemodAdd']
df['TotalSF']  = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['TotalBath'] = df['FullBath'] + 0.5*df['HalfBath'] + df['BsmtFullBath'] + 0.5*df['BsmtHalfBath']

feature_steps = [
    {"step": "HouseAge",  "detail": "2024 - YearBuilt → captures how old the house is"},
    {"step": "RemodAge",  "detail": "2024 - YearRemodAdd → time since last renovation"},
    {"step": "TotalSF",   "detail": "Basement + 1st Floor + 2nd Floor = total square footage"},
    {"step": "TotalBath", "detail": "Full + Half baths (weighted) for convenience score"}
]

# ─── 4. ENCODE CATEGORICALS ─────────────────────────────────────
le = LabelEncoder()
for col in cat_cols:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))

# ─── 5. SELECT TOP FEATURES ─────────────────────────────────────
top_features = [
    'OverallQual', 'GrLivArea', 'TotalSF', 'GarageCars',
    'TotalBsmtSF', 'HouseAge', 'TotalBath', 'LotArea',
    'YearBuilt', 'RemodAge'
]

X = df[top_features]
y = df['SalePrice']

# ─── 6. TRAIN/TEST SPLIT ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f" Train: {len(X_train)} | Test: {len(X_test)}")

# ─── 7. TRAIN MODEL 1 — Random Forest ───────────────────────────
print("\n Training Model 1: Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_mae  = mean_absolute_error(y_test, rf_pred)
rf_r2   = r2_score(y_test, rf_pred)
rf_cv   = cross_val_score(rf_model, X, y, cv=5, scoring='r2')
print(f"R²: {rf_r2:.4f} | MAE: ${rf_mae:,.0f} | CV Mean R²: {rf_cv.mean():.4f}")

# ─── 8. TRAIN MODEL 2 — Linear Regression ───────────────────────
# NOTE: Linear Regression needs scaled features for fair performance
print("\nTraining Model 2: Linear Regression...")
scaler  = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
X_scaled       = scaler.transform(X)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_mae  = mean_absolute_error(y_test, lr_pred)
lr_r2   = r2_score(y_test, lr_pred)
lr_cv   = cross_val_score(lr_model, X_scaled, y, cv=5, scoring='r2')
print(f"R²: {lr_r2:.4f} | MAE: ${lr_mae:,.0f} | CV Mean R²: {lr_cv.mean():.4f}")

# ─── 9. COMPARE & PICK WINNER ───────────────────────────────────
print("\n" + "="*55)
print("          MODEL COMPARISON RESULTS")
print("="*55)
print(f"{'Metric':<25} {'Random Forest':>14} {'Linear Reg':>14}")
print("-"*55)
print(f"{'R² Score':<25} {rf_r2:>14.4f} {lr_r2:>14.4f}")
print(f"{'MAE ($)':<25} {rf_mae:>14,.0f} {lr_mae:>14,.0f}")
print(f"{'CV Mean R²':<25} {rf_cv.mean():>14.4f} {lr_cv.mean():>14.4f}")
print("="*55)

# Decide winner based on R²
if rf_r2 >= lr_r2:
    winner        = "Random Forest Regressor"
    winner_model  = rf_model
    winner_r2     = rf_r2
    winner_mae    = rf_mae
    winner_cv     = rf_cv
    winner_pred   = rf_pred
    loser         = "Linear Regression"
    loser_r2      = lr_r2
    loser_mae     = lr_mae
    loser_cv      = lr_cv
else:
    winner        = "Linear Regression"
    winner_model  = lr_model
    winner_r2     = lr_r2
    winner_mae    = lr_mae
    winner_cv     = lr_cv
    winner_pred   = lr_pred
    loser         = "Random Forest Regressor"
    loser_r2      = rf_r2
    loser_mae     = rf_mae
    loser_cv      = rf_cv

print(f"\n Winner: {winner} (R² = {winner_r2:.4f})")

# ─── 10. FEATURE IMPORTANCE (Random Forest only) ────────────────
importances   = rf_model.feature_importances_
feat_imp      = dict(zip(top_features, [round(float(i)*100, 2) for i in importances]))
feat_imp_sorted = dict(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True))

# Linear Regression coefficients (as relative importance proxy)
coef_abs    = np.abs(lr_model.coef_)
coef_pct    = coef_abs / coef_abs.sum() * 100
lr_coef     = dict(zip(top_features, [round(float(v), 2) for v in coef_pct]))
lr_coef_sorted = dict(sorted(lr_coef.items(), key=lambda x: x[1], reverse=True))

# ─── 11. CORRELATION DATA ───────────────────────────────────────
corr_features = top_features + ['SalePrice']
corr_matrix   = df[corr_features].corr()['SalePrice'].drop('SalePrice').sort_values(ascending=False)
corr_data     = {k: round(float(v), 3) for k, v in corr_matrix.items()}

# ─── 12. ACTUAL VS PREDICTED SAMPLE (winner model) ──────────────
sample_idx    = np.random.choice(len(y_test), 20, replace=False)
actual_sample = [int(v) for v in y_test.iloc[sample_idx].values]
pred_sample   = [int(v) for v in winner_pred[sample_idx]]

# ─── 13. SAVE WINNER MODEL ──────────────────────────────────────
save_payload = {
    'model':   winner_model,
    'scaler':  scaler if winner == "Linear Regression" else None,
    'features': top_features
}
with open('model.pkl', 'wb') as f:
    pickle.dump(save_payload, f)

print(" Best model saved to model.pkl")

# ─── 14. SAVE METRICS ───────────────────────────────────────────
metrics = {
    # ── Winner stats (used by app.py) ──
    "accuracy":    round(winner_r2 * 100, 2),
    "r2":          round(winner_r2, 4),
    "mae":         round(winner_mae, 0),
    "train_size":  len(X_train),
    "test_size":   len(X_test),
    "raw_shape":   list(raw_shape),
    "algorithm":   winner,
    "n_estimators": 200,
    "top_features": top_features,
    "feature_importance": feat_imp_sorted,
    "correlation":  corr_data,
    "actual_sample": actual_sample,
    "pred_sample":   pred_sample,
    "cleaning_steps": cleaning_steps,
    "feature_steps":  feature_steps,

    # ── Full comparison (for dashboard / report) ──
    "model_comparison": {
        "model_1": {
            "name":       "Random Forest Regressor",
            "r2":         round(rf_r2, 4),
            "mae":        round(rf_mae, 0),
            "accuracy":   round(rf_r2 * 100, 2),
            "cv_mean_r2": round(rf_cv.mean(), 4),
            "cv_std":     round(rf_cv.std(), 4),
            "params":     {"n_estimators": 200, "max_depth": 15},
            "feature_importance": feat_imp_sorted
        },
        "model_2": {
            "name":       "Linear Regression",
            "r2":         round(lr_r2, 4),
            "mae":        round(lr_mae, 0),
            "accuracy":   round(lr_r2 * 100, 2),
            "cv_mean_r2": round(lr_cv.mean(), 4),
            "cv_std":     round(lr_cv.std(), 4),
            "params":     {"fit_intercept": True, "scaled": True},
            "coefficients": lr_coef_sorted
        },
        "winner": winner,
        "loser":  loser,
        "r2_difference":  round(abs(rf_r2 - lr_r2), 4),
        "mae_difference": round(abs(rf_mae - lr_mae), 0)
    }
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(" metrics.json saved!")

# ─── 15. PRINT SUMMARY ──────────────────────────────────────────
print("\n" + "="*55)
print("        TRAINING COMPLETE")
print("="*55)
print(f"  Model 1 — Random Forest : R² = {rf_r2:.4f} | MAE = ${rf_mae:,.0f}")
print(f"  Model 2 — Linear Reg    : R² = {lr_r2:.4f} | MAE = ${lr_mae:,.0f}")
print(f"   Winner : {winner}")
print(f"   Saved  : model.pkl + metrics.json")
print("="*55)
