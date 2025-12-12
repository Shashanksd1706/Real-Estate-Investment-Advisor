# src/preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

CLEAN_NUMERIC = [
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Age_of_Property",
    "Floor_No",
    "Total_Floors",
    "amenities_count",
    "BHK"
]

CLEAN_CATEGORICAL = [
    "City",
    "State",
    "Locality",
    "Property_Type",
    "Availability_Status"
]

def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning + engineered fields used for the unified pipeline.
    Keeps many original columns but ensures the required clean features exist.
    """
    df = df.copy()

    # drop duplicates
    if "ID" in df.columns:
        df = df.drop_duplicates(subset=["ID"])
    else:
        df = df.drop_duplicates()

    # numeric median fill
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # categorical fill
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for c in cat_cols:
        df[c] = df[c].fillna("Unknown")

    # price per sqft
    if "Price_per_SqFt" not in df.columns and {"Price_in_Lakhs", "Size_in_SqFt"}.issubset(df.columns):
        # Price_in_Lakhs -> convert to absolute if needed
        df["Price_per_SqFt"] = (df["Price_in_Lakhs"] * 100000) / df["Size_in_SqFt"]

    # age
    if "Age_of_Property" not in df.columns and "Year_Built" in df.columns:
        df["Age_of_Property"] = 2025 - df["Year_Built"]

    # amenities_count
    if "amenities_count" not in df.columns and "Amenities" in df.columns:
        df["amenities_count"] = df["Amenities"].apply(lambda x: 0 if x in (None, "None", "") else len(str(x).split(",")))

    # BHK numeric conversion if needed
    if "BHK" in df.columns and df["BHK"].dtype == object:
        df["BHK"] = df["BHK"].str.extract(r"(\d+)").astype(float).fillna(1)

    # Create targets if not present (safe fallback)
    if "Future_Price_5Y" not in df.columns and "Price_in_Lakhs" in df.columns:
        r = 0.08
        df["Future_Price_5Y"] = df["Price_in_Lakhs"] * ((1 + r) ** 5)

    if "Good_Investment" not in df.columns and "Price_in_Lakhs" in df.columns:
        median_price = df["Price_in_Lakhs"].median()
        df["Good_Investment"] = ((df["Price_in_Lakhs"] <= median_price) & (df.get("BHK", 1) >= 2)).astype(int)

    return df

def build_preprocessing_pipeline(df: pd.DataFrame):
    """
    Build a ColumnTransformer using only the CLEAN feature list
    and returns (preprocessor, feature_list).
    """
    # ensure requested columns exist in df (some might be missing -> pipeline will rely on provided columns at predict time)
    numeric_feats = [c for c in CLEAN_NUMERIC if c in df.columns]
    categorical_feats = [c for c in CLEAN_CATEGORICAL if c in df.columns]

    # numeric transformer: median impute + standard scale
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # categorical transformer: constant impute + one-hot
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))

    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_feats),
        ("cat", categorical_transformer, categorical_feats)
    ], remainder="drop")

    feature_list = numeric_feats + categorical_feats
    return preprocessor, feature_list
