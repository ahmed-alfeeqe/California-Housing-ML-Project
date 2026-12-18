from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 120

PROJECT_DIR = Path(__file__).resolve().parent
RAW_PATH = PROJECT_DIR / 'data' / 'raw' / 'california_housing.csv'
PROC_DIR = PROJECT_DIR / 'data' / 'processed'
FIG_DIR = PROJECT_DIR / 'reports' / 'figures'
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH)
df_clean = df.copy()
df_clean['ocean_proximity'] = df_clean['ocean_proximity'].str.strip().str.upper()

missing_before = int(df_clean['total_bedrooms'].isnull().sum())
median_bedrooms_eda = df_clean['total_bedrooms'].median()
df_clean['total_bedrooms'] = df_clean['total_bedrooms'].fillna(median_bedrooms_eda)

df_clean['rooms_per_household'] = df_clean['total_rooms'] / df_clean['households']
df_clean['bedrooms_per_room'] = df_clean['total_bedrooms'] / df_clean['total_rooms']
df_clean['population_per_household'] = df_clean['population'] / df_clean['households']

df_clean['is_value_capped'] = (df_clean['median_house_value'] >= 500001).astype(int)
df_clean['is_age_capped'] = (df_clean['housing_median_age'] >= 52).astype(int)

q1 = df_clean['median_house_value'].quantile(0.25)
q3 = df_clean['median_house_value'].quantile(0.75)
iqr_upper = q3 + 1.5 * (q3 - q1)
iqr_count = int((df_clean['median_house_value'] > iqr_upper).sum())

df_clean.to_csv(PROC_DIR / 'california_housing_clean.csv', index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
raw_missing = df.isnull().sum()
colors = ['#dc2626' if v > 0 else '#94a3b8' for v in raw_missing.values]
ax1.barh(raw_missing.index, raw_missing.values, color=colors)
ax1.set_title('Raw Missing Values by Column', fontweight='bold')
ax1.set_xlabel('Missing Rows')
for i, v in enumerate(raw_missing.values):
    if v > 0:
        ax1.text(v + 3, i, f'{v} ({v / len(df) * 100:.2f}%)', va='center', fontweight='bold', color='#b91c1c')
ax1.set_xlim(0, 260)
sns.histplot(df_clean['median_house_value'] / 1000, bins=50, kde=True, color='#0f766e', ax=ax2)
ax2.axvline(500.001, color='#dc2626', linestyle='--', linewidth=1.8, label=f'Census Cap $500,001 ({int(df_clean["is_value_capped"].sum())})')
ax2.axvline(iqr_upper / 1000, color='#d97706', linestyle=':', linewidth=1.8, label=f'IQR Fence ${iqr_upper / 1000:.1f}K')
ax2.set_title('Median House Value Distribution', fontweight='bold')
ax2.set_xlabel('Median House Value ($K)')
ax2.set_ylabel('Count')
ax2.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / '01_missing_and_outliers.png', dpi=150, bbox_inches='tight')
plt.close(fig)

cols = [
    ('housing_median_age', 'Housing Median Age (yrs)', None),
    ('total_rooms', 'Total Rooms', (0, 12000)),
    ('total_bedrooms', 'Total Bedrooms', (0, 2500)),
    ('population', 'Population', (0, 6000)),
    ('median_income', 'Median Income ($10K)', None),
    ('rooms_per_household', 'Rooms per Household', (0, 12)),
    ('bedrooms_per_room', 'Bedrooms per Room', (0.08, 0.5)),
    ('population_per_household', 'Population per Household', (0, 8)),
]
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, (col, title, lim) in zip(axes.flat, cols):
    vals = df_clean[col].clip(lim[0], lim[1]) if lim else df_clean[col]
    sns.histplot(vals, bins=35, kde=True, color='#1d4ed8', ax=ax)
    ax.set_title(title, fontsize=9.5, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Count', fontsize=8)
fig.suptitle('Numeric & Engineered Feature Distributions (n = 20,640)', fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / '02_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, ax = plt.subplots(figsize=(10.5, 7))
sc = ax.scatter(
    df_clean['longitude'],
    df_clean['latitude'],
    c=df_clean['median_house_value'] / 1000,
    s=df_clean['population'] / 100,
    cmap='viridis',
    alpha=0.55,
    edgecolors='none',
)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label('Median House Value ($K)', fontweight='bold')
ax.set_title('California Housing Prices by Location & Population', fontsize=12, fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.annotate('Bay Area', xy=(-122.4, 37.75), xytext=(-124.2, 38.6),
            arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.2), fontweight='bold', color='#b91c1c')
ax.annotate('Los Angeles / SoCal', xy=(-118.25, 34.05), xytext=(-121.6, 33.0),
            arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.2), fontweight='bold', color='#b91c1c')
plt.tight_layout()
plt.savefig(FIG_DIR / '03_geographical_price_map.png', dpi=150, bbox_inches='tight')
plt.close(fig)

order = df_clean.groupby('ocean_proximity')['median_house_value'].median().sort_values(ascending=False).index.tolist()
counts = df_clean['ocean_proximity'].value_counts().reindex(order)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette='crest', legend=False, ax=ax1)
ax1.set_title('Count by Ocean Proximity', fontweight='bold')
ax1.set_xlabel('Ocean Proximity')
ax1.set_ylabel('Block Groups')
ax1.tick_params(axis='x', rotation=15)
for i, v in enumerate(counts.values):
    ax1.text(i, v + 150, f'{v:,}', ha='center', fontweight='bold', fontsize=8.5)
ax1.set_ylim(0, counts.max() * 1.12)
sns.boxplot(data=df_clean, x='ocean_proximity', y=df_clean['median_house_value'] / 1000,
            order=order, hue='ocean_proximity', palette='viridis', legend=False, ax=ax2)
ax2.set_title('House Value by Ocean Proximity', fontweight='bold')
ax2.set_xlabel('Ocean Proximity')
ax2.set_ylabel('Median House Value ($K)')
ax2.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig(FIG_DIR / '04_ocean_proximity_analysis.png', dpi=150, bbox_inches='tight')
plt.close(fig)

corr_cols = [
    'median_house_value', 'median_income', 'housing_median_age', 'total_rooms',
    'total_bedrooms', 'population', 'households', 'latitude', 'longitude',
    'rooms_per_household', 'bedrooms_per_room', 'population_per_household',
]
corr = df_clean[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(10.5, 8))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, annot_kws={'size': 8}, ax=ax)
ax.set_title('Correlation Heatmap (Numeric & Engineered Features)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / '05_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5.2))
hb = ax.hexbin(df_clean['median_income'], df_clean['median_house_value'] / 1000,
               gridsize=45, cmap='YlGnBu', mincnt=1)
plt.colorbar(hb, ax=ax, label='Density')
slope, intercept = np.polyfit(df_clean['median_income'], df_clean['median_house_value'] / 1000, 1)
x_vals = np.linspace(df_clean['median_income'].min(), df_clean['median_income'].max(), 100)
r_val = df_clean['median_income'].corr(df_clean['median_house_value'])
ax.plot(x_vals, slope * x_vals + intercept, color='#f97316', linewidth=2.2, label=f'Linear Trend (r = {r_val:.3f})')
ax.axhline(500.001, color='#dc2626', linestyle='--', linewidth=1.6, label='Census Cap ($500,001)')
ax.set_title('Median Income vs Median House Value', fontsize=12, fontweight='bold')
ax.set_xlabel('Median Income ($10K)')
ax.set_ylabel('Median House Value ($K)')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(FIG_DIR / '06_income_vs_price_scatter.png', dpi=150, bbox_inches='tight')
plt.close(fig)

model_df = df.copy()
model_df['ocean_proximity'] = model_df['ocean_proximity'].str.strip().str.upper()
model_df = pd.get_dummies(model_df, columns=['ocean_proximity'], dtype=int)

X = model_df.drop(columns=['median_house_value'])
y = model_df['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_median_bedrooms = X_train['total_bedrooms'].median()
X_train['total_bedrooms'] = X_train['total_bedrooms'].fillna(train_median_bedrooms)
X_test['total_bedrooms'] = X_test['total_bedrooms'].fillna(train_median_bedrooms)

X_train['rooms_per_household'] = X_train['total_rooms'] / X_train['households']
X_train['bedrooms_per_room'] = X_train['total_bedrooms'] / X_train['total_rooms']
X_train['population_per_household'] = X_train['population'] / X_train['households']

X_test['rooms_per_household'] = X_test['total_rooms'] / X_test['households']
X_test['bedrooms_per_room'] = X_test['total_bedrooms'] / X_test['total_rooms']
X_test['population_per_household'] = X_test['population'] / X_test['households']

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model1 = LinearRegression()
model1.fit(X_train_scaled, y_train)
pred1 = model1.predict(X_test_scaled)
r2_1 = r2_score(y_test, pred1)
mae_1 = mean_absolute_error(y_test, pred1)
rmse_1 = root_mean_squared_error(y_test, pred1)
mape_1 = mean_absolute_percentage_error(y_test, pred1) * 100

model2 = DecisionTreeRegressor(max_depth=10, random_state=42)
model2.fit(X_train_scaled, y_train)
pred2 = model2.predict(X_test_scaled)
r2_2 = r2_score(y_test, pred2)
mae_2 = mean_absolute_error(y_test, pred2)
rmse_2 = root_mean_squared_error(y_test, pred2)
mape_2 = mean_absolute_percentage_error(y_test, pred2) * 100

model3 = KNeighborsRegressor(n_neighbors=7)
model3.fit(X_train_scaled, y_train)
pred3 = model3.predict(X_test_scaled)
r2_3 = r2_score(y_test, pred3)
mae_3 = mean_absolute_error(y_test, pred3)
rmse_3 = root_mean_squared_error(y_test, pred3)
mape_3 = mean_absolute_percentage_error(y_test, pred3) * 100

model4 = RandomForestRegressor(n_estimators=100, random_state=42)
model4.fit(X_train_scaled, y_train)
pred4 = model4.predict(X_test_scaled)
r2_4 = r2_score(y_test, pred4)
mae_4 = mean_absolute_error(y_test, pred4)
rmse_4 = root_mean_squared_error(y_test, pred4)
mape_4 = mean_absolute_percentage_error(y_test, pred4) * 100

model5 = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42)
model5.fit(X_train_scaled, y_train)
pred5 = model5.predict(X_test_scaled)
r2_5 = r2_score(y_test, pred5)
mae_5 = mean_absolute_error(y_test, pred5)
rmse_5 = root_mean_squared_error(y_test, pred5)
mape_5 = mean_absolute_percentage_error(y_test, pred5) * 100

results_df = pd.DataFrame({
    'Model': [
        'Linear Regression',
        'Decision Tree Regressor',
        'KNN Regressor',
        'Random Forest Regressor',
        'XGBoost Regressor',
    ],
    'R2_Score': [round(r2_1, 4), round(r2_2, 4), round(r2_3, 4), round(r2_4, 4), round(r2_5, 4)],
    'MAE': [round(mae_1, 2), round(mae_2, 2), round(mae_3, 2), round(mae_4, 2), round(mae_5, 2)],
    'RMSE': [round(rmse_1, 2), round(rmse_2, 2), round(rmse_3, 2), round(rmse_4, 2), round(rmse_5, 2)],
    'MAPE_Pct': [round(mape_1, 2), round(mape_2, 2), round(mape_3, 2), round(mape_4, 2), round(mape_5, 2)],
}).sort_values('R2_Score', ascending=False).reset_index(drop=True)

results_df.to_csv(PROC_DIR / 'model_comparison_metrics.csv', index=False)

plot_df = results_df.sort_values('R2_Score', ascending=True)
colors = ['#94a3b8'] * (len(plot_df) - 1) + ['#059669']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
bars1 = ax1.barh(plot_df['Model'], plot_df['R2_Score'], color=colors)
ax1.set_title('Test R2 Score (Variance Explained)', fontweight='bold')
ax1.set_xlabel('R2 Score (Higher is Better)')
ax1.set_xlim(0.45, 0.94)
for bar, val in zip(bars1, plot_df['R2_Score']):
    ax1.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f'{val:.4f}', va='center', fontweight='bold')
bars2 = ax2.barh(plot_df['Model'], plot_df['RMSE'] / 1000, color=colors)
ax2.set_title('Test RMSE ($ Thousands)', fontweight='bold')
ax2.set_xlabel('RMSE in $K (Lower is Better)')
ax2.set_xlim(0, plot_df['RMSE'].max() / 1000 * 1.18)
for bar, val in zip(bars2, plot_df['RMSE']):
    ax2.text(val / 1000 + 1.2, bar.get_y() + bar.get_height() / 2, f'${val:,.0f}', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / '07_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig)

model_lookup = {
    'Linear Regression': (model1, pred1),
    'Decision Tree Regressor': (model2, pred2),
    'KNN Regressor': (model3, pred3),
    'Random Forest Regressor': (model4, pred4),
    'XGBoost Regressor': (model5, pred5),
}
best_name = results_df.iloc[0]['Model']
best_model, best_pred = model_lookup[best_name]
residuals = y_test.values - best_pred

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
ax1.scatter(y_test / 1000, best_pred / 1000, alpha=0.28, s=14, color='#0f766e')
ax1.plot([0, 520], [0, 520], '--', color='#dc2626', linewidth=1.8, label='Ideal Fit (y = x)')
ax1.set_title(f'{best_name}: Actual vs Predicted', fontsize=10.5, fontweight='bold')
ax1.set_xlabel('Actual Price ($K)')
ax1.set_ylabel('Predicted Price ($K)')
ax1.set_xlim(0, 520)
ax1.set_ylim(0, 520)
ax1.legend()
sns.histplot(residuals / 1000, bins=45, kde=True, color='#2563eb', ax=ax2)
ax2.axvline(0, color='#dc2626', linestyle='--', linewidth=1.6, label='Zero Error')
ax2.axvline(residuals.mean() / 1000, color='#f97316', linestyle=':', linewidth=1.6, label=f'Mean Bias: ${residuals.mean():,.0f}')
ax2.set_title('Residuals (Actual - Predicted)', fontsize=10.5, fontweight='bold')
ax2.set_xlabel('Residual ($K)')
ax2.set_ylabel('Count')
ax2.legend()
importances = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=True).tail(10)
ax3.barh(importances.index, importances.values * 100, color='#1e3a8a')
ax3.set_title('Top 10 Feature Importances (%)', fontsize=10.5, fontweight='bold')
ax3.set_xlabel('Relative Importance (%)')
for i, v in enumerate(importances.values * 100):
    ax3.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=8)
ax3.set_xlim(0, importances.max() * 100 * 1.18)
plt.tight_layout()
plt.savefig(FIG_DIR / '08_best_model_diagnostics.png', dpi=150, bbox_inches='tight')
plt.close(fig)

print('Missing before:', missing_before, '| Missing after:', int(df_clean.isnull().sum().sum()))
print('Clean shape:', df_clean.shape, '| Value capped:', int(df_clean['is_value_capped'].sum()), '| Age capped:', int(df_clean['is_age_capped'].sum()), '| Above IQR:', iqr_count)
print(results_df.to_string(index=False))
print('Best Model:', best_name)
for feat, val in importances.sort_values(ascending=False).head(5).items():
    print(f'  {feat}: {val * 100:.2f}%')
