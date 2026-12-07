from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Dataset.csv"
OUT = ROOT / "outputs" / "level1"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA)

# TASK 1 – Data exploration and preprocessing
print("\nLEVEL 1 – TASK 1: DATA EXPLORATION")
print("Rows:", df.shape[0], "| Columns:", df.shape[1])
print("\nColumn data types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Fill only the missing cuisine entries with a transparent placeholder.
df["Cuisines"] = df["Cuisines"].fillna("Unknown")
df["Country Code"] = pd.to_numeric(df["Country Code"], errors="coerce").astype("Int64")
df["Price range"] = pd.to_numeric(df["Price range"], errors="coerce")
df["Aggregate rating"] = pd.to_numeric(df["Aggregate rating"], errors="coerce")

df.to_csv(OUT / "cleaned_restaurants.csv", index=False)
rating_counts = df["Aggregate rating"].value_counts().sort_index()
rating_counts.to_csv(OUT / "rating_distribution.csv", header=["Restaurant count"])

plt.figure(figsize=(10, 5))
plt.hist(df["Aggregate rating"], bins=25, edgecolor="black")
plt.title("Distribution of Restaurant Aggregate Ratings")
plt.xlabel("Aggregate rating")
plt.ylabel("Number of restaurants")
plt.tight_layout()
plt.savefig(OUT / "rating_distribution.png", dpi=300)
plt.close()

# TASK 2 – Descriptive analysis
print("\nLEVEL 1 – TASK 2: NUMERICAL SUMMARY")
print(df.select_dtypes(include="number").describe().T)
df.select_dtypes(include="number").describe().T.to_csv(OUT / "numerical_summary.csv")

print("\nTop 10 cities:\n", df["City"].value_counts().head(10))
df["City"].value_counts().head(10).to_csv(OUT / "top_cities.csv", header=["Restaurant count"])

cuisine_counts = (df["Cuisines"].str.split(", ").explode()
                  .value_counts().head(15))
print("\nTop cuisines:\n", cuisine_counts)
cuisine_counts.to_csv(OUT / "top_cuisines.csv", header=["Restaurant count"])

plt.figure(figsize=(11, 6))
plt.barh(cuisine_counts.index[::-1], cuisine_counts.values[::-1])
plt.title("15 Most Common Cuisines")
plt.xlabel("Restaurant listings")
plt.ylabel("Cuisine")
plt.tight_layout()
plt.savefig(OUT / "top_cuisines.png", dpi=300)
plt.close()

# TASK 3 – Geospatial analysis
print("\nLEVEL 1 – TASK 3: GEOSPATIAL ANALYSIS")
print("Restaurants by city (top 10):\n", df["City"].value_counts().head(10))
print("Correlation with rating:\n",
      df[["Latitude", "Longitude", "Aggregate rating"]].corr())

# Global view. Clustered markers keep the map usable.
map_data = df.dropna(subset=["Latitude", "Longitude"]).copy()
restaurant_map = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB positron")
cluster = MarkerCluster().add_to(restaurant_map)
for row in map_data.itertuples(index=False):
    popup = f"{row[1]} | {row[3]} | Rating: {row[17]}"
    folium.Marker(
        location=[row[8], row[7]],
        popup=popup,
        tooltip=str(row[1])
    ).add_to(cluster)
restaurant_map.save(str(OUT / "restaurant_locations.html"))

print(f"\nLevel 1 completed. Results saved in: {OUT}")
