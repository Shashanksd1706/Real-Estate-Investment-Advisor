import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.utils import load_data
from src.preprocessing import clean_and_engineer

# Directory where EDA images will be saved
OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_fig(fig, filename):
    """Save figure in the eda_outputs directory."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")


def run_full_eda(path="data/india_housing_prices.csv"):
    print("Running Full EDA...")
    
    df = load_data(path)
    df = clean_and_engineer(df)

    # --------------------------------------------------------------------
    # 1. Price Distribution
    # --------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df["Price_in_Lakhs"], bins=30, kde=True)
    plt.title("1. Distribution of Property Prices (Lakhs)")
    save_fig(fig, "1_price_distribution.png")

    # --------------------------------------------------------------------
    # 2. Size Distribution
    # --------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df["Size_in_SqFt"], bins=30, kde=True)
    plt.title("2. Distribution of Property Sizes (SqFt)")
    save_fig(fig, "2_size_distribution.png")

    # --------------------------------------------------------------------
    # 3. Price per SqFt by Property Type
    # --------------------------------------------------------------------
    if "Property_Type" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(x="Property_Type", y="Price_per_SqFt", data=df)
        plt.title("3. Price per SqFt by Property Type")
        save_fig(fig, "3_price_per_sqft_by_type.png")

    # --------------------------------------------------------------------
    # 4. Size vs Price
    # --------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="Size_in_SqFt", y="Price_in_Lakhs",
                    hue=df["Property_Type"] if "Property_Type" in df else None)
    plt.title("4. Size vs Price")
    save_fig(fig, "4_size_vs_price.png")

    # --------------------------------------------------------------------
    # 5. Outliers in Price per SqFt
    # --------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["Price_per_SqFt"])
    plt.title("5. Outliers in Price per SqFt")
    save_fig(fig, "5_outliers_price_per_sqft.png")

    # --------------------------------------------------------------------
    # 6. Avg Price per SqFt by State
    # --------------------------------------------------------------------
    if "State" in df.columns:
        fig = plt.figure(figsize=(10, 5))
        df.groupby("State")["Price_per_SqFt"].mean().sort_values(ascending=False).plot(kind="bar")
        plt.title("6. Average Price per SqFt by State")
        save_fig(fig, "6_avg_price_per_sqft_by_state.png")

    # --------------------------------------------------------------------
    # 7. Avg Property Price by City
    # --------------------------------------------------------------------
    if "City" in df.columns:
        fig = plt.figure(figsize=(10, 5))
        df.groupby("City")["Price_in_Lakhs"].mean().sort_values(ascending=False).plot(kind="bar")
        plt.title("7. Average Price by City")
        save_fig(fig, "7_avg_price_by_city.png")

    # --------------------------------------------------------------------
    # 8. Median Age of Properties by Locality
    # --------------------------------------------------------------------
    if "Locality" in df.columns:
        fig = plt.figure(figsize=(10, 5))
        df.groupby("Locality")["Age_of_Property"].median().sort_values(ascending=False).head(10).plot(kind="bar")
        plt.title("8. Median Age by Locality (Top 10)")
        save_fig(fig, "8_median_age_by_locality.png")

    # --------------------------------------------------------------------
    # 9. BHK Distribution Across Cities
    # --------------------------------------------------------------------
    if "City" in df.columns:
        fig = plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x="City", hue="BHK")
        plt.title("9. BHK Distribution Across Cities")
        save_fig(fig, "9_bhk_distribution_across_cities.png")

    # --------------------------------------------------------------------
    # 10. Price Trends for Top 5 Localities (Proxy: Year Built)
    # --------------------------------------------------------------------
    if "Locality" in df.columns:
        fig = plt.figure(figsize=(10, 5))
        top5 = df.groupby("Locality")["Price_in_Lakhs"].mean().nlargest(5).index

        for loc in top5:
            subset = df[df["Locality"] == loc].sort_values("Year_Built")
            plt.plot(subset["Year_Built"], subset["Price_in_Lakhs"], marker="o", label=loc)

        plt.legend()
        plt.title("10. Price Trends for Top Localities (Year Built as Proxy)")
        save_fig(fig, "10_price_trends_top5_localities.png")

    # --------------------------------------------------------------------
    # 11. Correlation Heatmap
    # --------------------------------------------------------------------
    fig = plt.figure(figsize=(12, 8))
    sns.heatmap(df.select_dtypes(include=['number']).corr(), annot=True, cmap="coolwarm")
    plt.title("11. Correlation Heatmap")
    save_fig(fig, "11_correlation_heatmap.png")

    # --------------------------------------------------------------------
    # 12. Nearby Schools vs Price per SqFt
    # --------------------------------------------------------------------
    if "Nearby_Schools" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Nearby_Schools", y="Price_per_SqFt")
        plt.title("12. Nearby Schools vs Price per SqFt")
        save_fig(fig, "12_schools_vs_price_per_sqft.png")

    # --------------------------------------------------------------------
    # 13. Nearby Hospitals vs Price per SqFt
    # --------------------------------------------------------------------
    if "Nearby_Hospitals" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Nearby_Hospitals", y="Price_per_SqFt")
        plt.title("13. Nearby Hospitals vs Price per SqFt")
        save_fig(fig, "13_hospitals_vs_price_per_sqft.png")

    # --------------------------------------------------------------------
    # 14. Price by Furnished Status
    # --------------------------------------------------------------------
    if "Furnished_Status" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Furnished_Status", y="Price_in_Lakhs")
        plt.title("14. Price by Furnished Status")
        save_fig(fig, "14_price_by_furnished_status.png")

    # --------------------------------------------------------------------
    # 15. Facing Direction vs Price per SqFt
    # --------------------------------------------------------------------
    if "Facing_Direction" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Facing_Direction", y="Price_per_SqFt")
        plt.title("15. Price per SqFt by Facing Direction")
        save_fig(fig, "15_price_per_sqft_by_facing.png")

    # --------------------------------------------------------------------
    # 16. Owner Type Count
    # --------------------------------------------------------------------
    if "Owner_Type" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        df["Owner_Type"].value_counts().plot(kind="bar")
        plt.title("16. Owner Type Distribution")
        save_fig(fig, "16_owner_type_counts.png")

    # --------------------------------------------------------------------
    # 17. Availability Status Count
    # --------------------------------------------------------------------
    if "Availability_Status" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        df["Availability_Status"].value_counts().plot(kind="bar")
        plt.title("17. Availability Status Distribution")
        save_fig(fig, "17_availability_status_counts.png")

    # --------------------------------------------------------------------
    # 18. Parking Space vs Price
    # --------------------------------------------------------------------
    if "Parking_Space" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Parking_Space", y="Price_in_Lakhs")
        plt.title("18. Parking Space vs Price")
        save_fig(fig, "18_parking_vs_price.png")

    # --------------------------------------------------------------------
    # 19. Amenities Count vs Price per SqFt
    # --------------------------------------------------------------------
    if "amenities_count" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.scatterplot(data=df, x="amenities_count", y="Price_per_SqFt")
        plt.title("19. Amenities Count vs Price per SqFt")
        save_fig(fig, "19_amenities_vs_price_per_sqft.png")

    # --------------------------------------------------------------------
    # 20. Public Transport Accessibility vs Price per SqFt
    # --------------------------------------------------------------------
    if "Public_Transport_Accessibility" in df.columns:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Public_Transport_Accessibility", y="Price_per_SqFt")
        plt.title("20. Public Transport Accessibility vs Price per SqFt")
        save_fig(fig, "20_public_transport_vs_price_per_sqft.png")

    print("\n✔ EDA Completed! All files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    run_full_eda()
