from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Dataset.csv"
OUT = ROOT / "outputs" / "level3"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA)
df["Cuisines"] = df["Cuisines"].fillna("Unknown")

# TASK 1 – Predictive modelling
print("\nLEVEL 3 – TASK 1: PREDICTIVE MODELLING")
data = df.copy()
data["Restaurant Name Length"] = data["Restaurant Name"].str.len()
data["Address Length"] = data["Address"].str.len()
data["Has Table Booking"] = data["Has Table booking"].map({"Yes": 1, "No": 0})
data["Has Online Delivery"] = data["Has Online delivery"].map({"Yes": 1, "No": 0})
data["Is Delivering Now"] = data["Is delivering now"].map({"Yes": 1, "No": 0})

target = "Aggregate rating"
# Exclude ID, raw address/name, and rating-derived columns to reduce leakage.
feature_cols = [
    "Country Code", "City", "Locality", "Longitude", "Latitude",
    "Cuisines", "Average Cost for two", "Currency",
    "Has Table Booking", "Has Online Delivery", "Is Delivering Now",
    "Price range", "Votes", "Restaurant Name Length", "Address Length"
]
X = data[feature_cols]
y = data[target]

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

numeric_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_preprocess, numeric_features),
    ("cat", categorical_preprocess, categorical_features)
])

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
}
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

results = []
fitted_models = {}
for name, estimator in models.items():
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions)
    })
    fitted_models[name] = pipeline

scores = pd.DataFrame(results).sort_values("RMSE")
print(scores.to_string(index=False))
scores.to_csv(OUT / "model_comparison.csv", index=False)
best_name = scores.iloc[0]["Model"]
joblib.dump(fitted_models[best_name], OUT / "best_rating_model.joblib")
print("Best model by lowest RMSE:", best_name)

# TASK 2 – Customer preference analysis
print("\nLEVEL 3 – TASK 2: CUSTOMER PREFERENCE ANALYSIS")
long_cuisines = (df[["Cuisines", "Aggregate rating", "Votes"]]
                 .dropna(subset=["Cuisines"])
                 .assign(Cuisine=lambda x: x["Cuisines"].str.split(", "))
                 .explode("Cuisine"))
popular = long_cuisines.groupby("Cuisine").agg(
    Restaurant_Count=("Cuisine", "size"),
    Total_Votes=("Votes", "sum"),
    Average_Rating=("Aggregate rating", "mean")
).sort_values("Total_Votes", ascending=False)
print("\nTop cuisines by total votes:\n", popular.head(15).round(2))
popular.head(30).to_csv(OUT / "cuisine_preference_analysis.csv")

# Exclude very rare cuisines from the average-rating comparison for stability.
reliable = popular[popular["Restaurant_Count"] >= 20].sort_values(
    "Average_Rating", ascending=False
).head(15)
reliable.to_csv(OUT / "top_rated_cuisines_min20.csv")
plt.figure(figsize=(11, 6))
plt.barh(reliable.index[::-1], reliable["Average_Rating"].values[::-1], edgecolor="black")
plt.title("Top-Rated Cuisines (at least 20 restaurant listings)")
plt.xlabel("Average aggregate rating")
plt.ylabel("Cuisine")
plt.tight_layout()
plt.savefig(OUT / "top_rated_cuisines.png", dpi=300)
plt.close()

# TASK 3 – Data visualization
print("\nLEVEL 3 – TASK 3: DATA VISUALIZATION")
plt.figure(figsize=(10, 5))
plt.hist(df["Aggregate rating"], bins=25, edgecolor="black")
plt.title("Distribution of Aggregate Ratings")
plt.xlabel("Aggregate rating")
plt.ylabel("Restaurant count")
plt.tight_layout()
plt.savefig(OUT / "rating_histogram.png", dpi=300)
plt.close()

top_cities = df["City"].value_counts().head(10).index
city_ratings = (df[df["City"].isin(top_cities)]
                .groupby("City")["Aggregate rating"].mean()
                .sort_values(ascending=False))
plt.figure(figsize=(11, 6))
plt.barh(city_ratings.index[::-1], city_ratings.values[::-1], edgecolor="black")
plt.title("Average Restaurant Rating in the 10 Cities with Most Listings")
plt.xlabel("Average aggregate rating")
plt.ylabel("City")
plt.tight_layout()
plt.savefig(OUT / "city_average_ratings.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))
plt.scatter(df["Votes"], df["Aggregate rating"], alpha=0.35)
plt.title("Votes vs Aggregate Rating")
plt.xlabel("Number of votes")
plt.ylabel("Aggregate rating")
plt.tight_layout()
plt.savefig(OUT / "votes_vs_rating.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
corr = df[["Longitude", "Latitude", "Average Cost for two",
           "Price range", "Votes", "Aggregate rating"]].corr()
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
plt.title("Correlation Heatmap of Numeric Features")
plt.tight_layout()
plt.savefig(OUT / "numeric_correlation_heatmap.png", dpi=300)
plt.close()

print(f"\nLevel 3 completed. Results saved in: {OUT}")
