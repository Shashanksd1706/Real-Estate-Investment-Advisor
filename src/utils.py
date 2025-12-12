# src/utils.py
import os
import pandas as pd
import numpy as np

def load_data(path="data/india_housing_prices.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    # generate small synthetic dataset for testing
    rng = np.random.default_rng(42)
    n = 2000
    states = ["Karnataka","Maharashtra","Tamil Nadu","Delhi","Gujarat"]
    cities = ["CityA","CityB","CityC","CityD","CityE"]
    property_types = ["Apartment","Villa","House"]

    sqft = rng.integers(500, 3000, n)
    bhk = rng.integers(1, 5, n)
    price_lakhs = (sqft * rng.uniform(2.5, 10.0, n) / 1000) + bhk * rng.uniform(5, 15, n)
    year_built = rng.integers(1990, 2024, n)

    df = pd.DataFrame({
        "ID": np.arange(1, n+1),
        "State": rng.choice(states, n),
        "City": rng.choice(cities, n),
        "Locality": ["Locality_"+str(i%50) for i in range(n)],
        "Property_Type": rng.choice(property_types, n),
        "BHK": bhk,
        "Size_in_SqFt": sqft,
        "Price_in_Lakhs": np.round(price_lakhs, 2),
        "Year_Built": year_built,
        "Furnished_Status": rng.choice(["Unfurnished","Semi","Fully"], n),
        "Floor_No": rng.integers(0, 15, n),
        "Total_Floors": rng.integers(1, 25, n),
        "Nearby_Schools": rng.integers(0, 10, n),
        "Nearby_Hospitals": rng.integers(0, 5, n),
        "Public_Transport_Accessibility": rng.choice(["Poor","Average","Good"], n),
        "Parking_Space": rng.choice(["Yes","No"], n),
        "Security": rng.choice(["Gated","CCTV","Guard","None"], n),
        "Amenities": rng.choice(["Gym,Pool","Gym","Pool","Clubhouse","None"], n),
        "Facing": rng.choice(["North","South","East","West"], n),
        "Owner_Type": rng.choice(["Individual","Builder","Agent"], n),
        "Availability_Status": rng.choice(["Ready_to_Move","Under_Construction","Sold"], n)
    })

    df["Price_per_SqFt"] = (df["Price_in_Lakhs"] * 100000) / df["Size_in_SqFt"]
    df["Age_of_Property"] = 2025 - df["Year_Built"]
    df["amenities_count"] = df["Amenities"].apply(lambda x: 0 if x in (None,"None","") else len(str(x).split(",")))
    df["Future_Price_5Y"] = df["Price_in_Lakhs"] * (1.08 ** 5)
    df["Good_Investment"] = ((df["Price_in_Lakhs"] <= df["Price_in_Lakhs"].median()) & (df["BHK"]>=2)).astype(int)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Synthetic dataset generated at {path}")
    return df
