"""
Taxi Data Visualization
Explore the Seaborn taxis dataset, clean missing values, and create
Matplotlib/Pandas and Seaborn visualizations.

Run:
    python -m pip install pandas matplotlib seaborn
    python src/taxi_visualization.py

The taxis dataset is loaded through seaborn.load_dataset(), which may
require an internet connection the first time it is downloaded.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------
# 1. Project paths and dataset loading
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def load_taxis_data():
    """Load the built-in Seaborn taxis dataset."""
    df = sns.load_dataset("taxis")
    print("\nDataset loaded successfully.")
    print("\nFirst five rows:")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nDataset information:")
    df.info()
    return df


# ---------------------------------------------------------------------
# 2. Inspect and handle missing values
# ---------------------------------------------------------------------
def clean_missing_values(df):
    """Report missingness, remove unusable critical rows, and impute others."""
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())
    print("\nColumns containing missing values:")
    print(df.columns[df.isnull().any()].tolist())

    cleaned = df.copy()

    # Convert timestamps before checking whether they can be used.
    cleaned["pickup"] = pd.to_datetime(cleaned["pickup"], errors="coerce")

    # Pickup time and fare are essential for the requested time/fare analysis.
    cleaned = cleaned.dropna(subset=["pickup", "fare"])

    # Numeric columns: median is less affected by extreme values than mean.
    numeric_cols = cleaned.select_dtypes(include="number").columns
    for column in numeric_cols:
        if cleaned[column].isna().any():
            median_value = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(median_value)

    # Categorical columns: replace missing entries with the most frequent value.
    categorical_cols = cleaned.select_dtypes(
        include=["object", "category", "string"]
    ).columns
    for column in categorical_cols:
        if cleaned[column].isna().any():
            mode_values = cleaned[column].mode(dropna=True)
            if not mode_values.empty:
                cleaned[column] = cleaned[column].fillna(mode_values.iloc[0])

    print("\nMissing values after cleaning:")
    print(cleaned.isnull().sum())
    print("\nCleaned dataset shape:", cleaned.shape)
    return cleaned


# ---------------------------------------------------------------------
# 3. Matplotlib / Pandas visualizations
# ---------------------------------------------------------------------
def create_matplotlib_visualizations(df):
    # 3.1 Line chart: fare over pickup time
    line_data = df.dropna(subset=["pickup", "fare"]).sort_values("pickup")
    plt.figure(figsize=(12, 6))
    plt.plot(line_data["pickup"], line_data["fare"], linewidth=1)
    plt.title("Taxi Fare Over Pickup Time")
    plt.xlabel("Pickup Timestamp")
    plt.ylabel("Fare")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_fare_over_time.png", dpi=300)
    plt.close()

    # 3.2 Bar chart: total fare by pickup borough
    borough_fares = (
        df.dropna(subset=["pickup_borough", "fare"])
        .groupby("pickup_borough", observed=False)["fare"]
        .sum()
        .sort_values(ascending=False)
    )
    plt.figure(figsize=(9, 5))
    borough_fares.plot(kind="bar")
    plt.title("Total Fare by Pickup Borough")
    plt.xlabel("Pickup Borough")
    plt.ylabel("Total Fare")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_total_fare_by_borough.png", dpi=300)
    plt.close()

    # 3.3 Pie chart: trips by payment method
    payment_counts = df["payment"].value_counts(dropna=False)
    plt.figure(figsize=(7, 7))
    plt.pie(
        payment_counts.values,
        labels=payment_counts.index.astype(str),
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("Trip Distribution by Payment Method")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_payment_method_pie.png", dpi=300)
    plt.close()

    # 3.4 Histogram: distance distribution
    plt.figure(figsize=(9, 5))
    plt.hist(df["distance"].dropna(), bins=30, edgecolor="black")
    plt.title("Distribution of Trip Distance")
    plt.xlabel("Distance")
    plt.ylabel("Number of Trips")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_distance_histogram.png", dpi=300)
    plt.close()

    # 3.5 Box plot: tip distribution by pickup borough
    box_data = df.dropna(subset=["pickup_borough", "tip"])
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=box_data, x="pickup_borough", y="tip")
    plt.title("Tip Amount Distribution by Pickup Borough")
    plt.xlabel("Pickup Borough")
    plt.ylabel("Tip Amount")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_tip_boxplot_by_borough.png", dpi=300)
    plt.close()


# ---------------------------------------------------------------------
# 4. Seaborn visualizations
# ---------------------------------------------------------------------
def create_seaborn_visualizations(df):
    # 4.1 Count plot: trips by pickup borough
    count_data = df.dropna(subset=["pickup_borough"])
    plt.figure(figsize=(9, 5))
    sns.countplot(data=count_data, x="pickup_borough",
                  order=count_data["pickup_borough"].value_counts().index)
    plt.title("Number of Trips by Pickup Borough")
    plt.xlabel("Pickup Borough")
    plt.ylabel("Number of Trips")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_trip_count_by_borough.png", dpi=300)
    plt.close()

    # 4.2 Scatter plot: distance against fare, colored by pickup borough
    scatter_data = df.dropna(subset=["distance", "fare", "pickup_borough"])
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=scatter_data, x="distance", y="fare",
        hue="pickup_borough", alpha=0.65
    )
    plt.title("Relationship Between Trip Distance and Fare")
    plt.xlabel("Distance")
    plt.ylabel("Fare")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_distance_vs_fare_scatter.png", dpi=300)
    plt.close()

    # 4.3 Heatmap: correlation among requested numeric variables
    numeric_columns = ["distance", "fare", "tip", "tolls", "total"]
    correlation = df[numeric_columns].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap of Taxi Trip Variables")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_numeric_correlation_heatmap.png", dpi=300)
    plt.close()

    # 4.4 Pair plot: use the five most frequent pickup zones for readability.
    pair_columns = ["distance", "fare", "tip", "total", "pickup_zone"]
    pair_data = df[pair_columns].dropna()
    top_zones = pair_data["pickup_zone"].value_counts().head(5).index
    pair_data = pair_data[pair_data["pickup_zone"].isin(top_zones)]

    if not pair_data.empty:
        pair_grid = sns.pairplot(
            pair_data, vars=["distance", "fare", "tip", "total"],
            hue="pickup_zone", corner=True, diag_kind="hist"
        )
        pair_grid.fig.suptitle(
            "Pairwise Relationships by Most Frequent Pickup Zones",
            y=1.02
        )
        pair_grid.savefig(OUTPUT_DIR / "09_pairplot_by_pickup_zone.png", dpi=300)
        plt.close(pair_grid.fig)

    # 4.5 Violin plot: fare distribution by payment method
    violin_data = df.dropna(subset=["payment", "fare"])
    plt.figure(figsize=(9, 6))
    sns.violinplot(data=violin_data, x="payment", y="fare", cut=0)
    plt.title("Fare Distribution by Payment Method")
    plt.xlabel("Payment Method")
    plt.ylabel("Fare")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "10_fare_violin_by_payment.png", dpi=300)
    plt.close()


# ---------------------------------------------------------------------
# 5. Run the complete analysis
# ---------------------------------------------------------------------
def main():
    raw_df = load_taxis_data()
    cleaned_df = clean_missing_values(raw_df)

    # Save the cleaned dataset for reuse in later analysis.
    cleaned_df.to_csv(OUTPUT_DIR / "cleaned_taxis_data.csv", index=False)

    create_matplotlib_visualizations(cleaned_df)
    create_seaborn_visualizations(cleaned_df)

    print("\nAnalysis completed.")
    print(f"Cleaned data and charts are saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
