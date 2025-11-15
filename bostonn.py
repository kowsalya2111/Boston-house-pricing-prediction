import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

print("Loading Boston Housing dataset from CMU source...")
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)


data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

columns = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
]

df = pd.DataFrame(data, columns=columns)
df['PRICE'] = target

print("\nDataset Preview:")
print(df.head())

# ----------------------------
# Data Preprocessing
# ----------------------------
print("\nChecking for missing values:")
print(df.isnull().sum())

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap (Boston Housing)")
plt.show()

# Split features and target
X = df.drop('PRICE', axis=1)
y = df['PRICE']

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ----------------------------
# Model 1: Linear Regression
# ----------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# Evaluate
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("\nLinear Regression Results:")
print("MSE:", mse_lr)
print("R² Score:", r2_lr)

# ----------------------------
# Model 2: Ridge Regression
# ----------------------------
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)
y_pred_ridge = ridge_model.predict(X_test)

# Evaluate
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

print("\nRidge Regression Results:")
print("MSE:", mse_ridge)
print("R² Score:", r2_ridge)

# ----------------------------
# Visualization: Predictions
# ----------------------------
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred_lr, color='blue', label='Linear Regression')
plt.scatter(y_test, y_pred_ridge, color='red', label='Ridge Regression')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Boston Housing - Actual vs Predicted Prices")
plt.legend()
plt.show()

# ----------------------------
# Conclusion
# ----------------------------
if r2_ridge > r2_lr:
    print("\n✅ Ridge Regression performed better with R² =", r2_ridge)
else:
    print("\n✅ Linear Regression performed better with R² =", r2_lr)
