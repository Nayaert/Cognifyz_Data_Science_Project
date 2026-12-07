from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Dataset.csv"
OUT = ROOT / "outputs" / "level2"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA)
df["Cuisines"] = df["Cuisines"].fillna("Unknown")

# TASK 1 – Table booking and online delivery
print("\nLEVEL 2 – TASK 1: TABLE BOOKING AND ONLINE DELIVERY")
for col in ["Has Table booking", "Has Online delivery"]:
    counts = df[col].value_counts()
    percentages = df[col].value_counts(normalize=True).mul(100).round(2)
    print(f"\n{col} counts:\n{counts}")
    print(f"{col} percentages:\n{percentages}")
    percentages.to_csv(OUT / f"{col.lower().replace(' ', '_')}_percentage.csv")

booking_rating = df.groupby("Has Table booking")["Aggregate rating"].mean().round(3)
print("\nAverage rating by table booking:\n", booking_rating)
booking_rating.to_csv(OUT / "average_rating_by_table_booking.csv")

delivery_by_price = pd.crosstab(
    df["Price range"], df["Has Online delivery"], normalize="index"
).mul(100).round(2)
print("\nOnline delivery percentage within each price range:\n", delivery_by_price)
delivery_by_price.to_csv(OUT / "delivery_by_price_range.csv")

# TASK 2 – Price range analysis
print("\nLEVEL 2 – TASK 2: PRICE RANGE ANALYSIS")
price_counts = df["Price range"].value_counts().sort_index()
price_ratings = df.groupby("Price range")["Aggregate rating"].mean().round(3)
print("\nRestaurant count by price range:\n", price_counts)
print("\nAverage rating by price range:\n", price_ratings)
price_counts.to_csv(OUT / "price_range_counts.csv", header=["Restaurant count"])
price_ratings.to_csv(OUT / "average_rating_by_price_range.csv", header=["Average rating"])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(price_counts.index.astype(str), price_counts.values, edgecolor="black")
axes[0].set_title("Restaurants by Price Range")
axes[0].set_xlabel("Price range")
axes[0].set_ylabel("Restaurant count")
axes[1].bar(price_ratings.index.astype(str), price_ratings.values, edgecolor="black")
axes[1].set_title("Average Rating by Price Range")
axes[1].set_xlabel("Price range")
axes[1].set_ylabel("Average rating")
fig.tight_layout()
fig.savefig(OUT / "price_range_analysis.png", dpi=300)
plt.close(fig)

# TASK 3 – Feature engineering
print("\nLEVEL 2 – TASK 3: FEATURE ENGINEERING")
df["Restaurant Name Length"] = df["Restaurant Name"].str.len()
df["Address Length"] = df["Address"].str.len()
df["Has Table Booking"] = df["Has Table booking"].map({"Yes": 1, "No": 0})
df["Has Online Delivery"] = df["Has Online delivery"].map({"Yes": 1, "No": 0})
df["Is Delivering Now"] = df["Is delivering now"].map({"Yes": 1, "No": 0})

new_features = [
    "Restaurant Name", "Address", "Restaurant Name Length", "Address Length",
    "Has Table booking", "Has Table Booking",
    "Has Online delivery", "Has Online Delivery", "Is Delivering Now"
]
print(df[new_features].head(10).to_string(index=False))
df.to_csv(OUT / "restaurant_features_engineered.csv", index=False)

print(f"\nLevel 2 completed. Results saved in: {OUT}")
