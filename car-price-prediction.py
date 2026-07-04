import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

sns.set_style("whitegrid")

DATA_PATH = "car data.csv"  
df = pd.read_csv(DATA_PATH)

print("First 5 rows:\n", df.head())
print("\nShape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nColumns:\n",df.columns)

current_year = 2026
df["Car_Age"] = current_year - df["Year"]
df.drop(columns=["Year"], inplace=True)

df.drop(columns=["Car_Name"], inplace=True)

# Encode categorical columns
cat_cols = ["Fuel_Type", "Selling_type", "Transmission"]
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

print("\nEncoded categories:")
for col, le in le_dict.items():
    print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price")
plt.title("Present Price vs Selling Price")
plt.tight_layout()
plt.savefig("price_scatter.png", dpi=150)
plt.close()


X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"model": model, "MAE": mae, "RMSE": rmse, "R2": r2, "preds": preds}

    print(f"\n{name}")
    print(f"  MAE  : {mae:.3f} (lakhs)")
    print(f"  RMSE : {rmse:.3f} (lakhs)")
    print(f"  R2   : {r2:.3f}")

best_name = max(results, key=lambda k: results[k]["R2"])
best_model = results[best_name]["model"]
print(f"\nBest model: {best_name} (R2 = {results[best_name]['R2']:.3f})")

if best_name == "Random Forest":
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)
    print("\nFeature importance:\n", importances)

    plt.figure(figsize=(7, 5))
    importances.plot(kind="bar", color="teal")
    plt.title("Feature Importance (Random Forest)")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

# Actual vs Predicted plot for best model
plt.figure(figsize=(7, 6))
plt.scatter(y_test, results[best_name]["preds"], alpha=0.7, color="darkorange")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=2)
plt.xlabel("Actual Selling Price (lakhs)")
plt.ylabel("Predicted Selling Price (lakhs)")
plt.title(f"Actual vs Predicted — {best_name}")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

sample_car = pd.DataFrame({
    "Present_Price": [9.5],
    "Driven_kms": [30000],
    "Fuel_Type": [le_dict["Fuel_Type"].transform(["Petrol"])[0]],
    "Selling_type": [le_dict["Selling_type"].transform(["Dealer"])[0]],
    "Transmission": [le_dict["Transmission"].transform(["Manual"])[0]],
    "Owner": [0],
    "Car_Age": [5],
})
sample_car = sample_car[X.columns]  # match column order
predicted_price = best_model.predict(sample_car)[0]
print(f"\nSample prediction -> Estimated Selling Price: {predicted_price:.2f} lakhs")

print("\nDone. Charts saved: correlation_heatmap.png, price_scatter.png, "
      "actual_vs_predicted.png, feature_importance.png")
