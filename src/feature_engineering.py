import pandas as pd
from datetime import datetime


def _create_mileage_per_year(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    current_year = datetime.now().year
    car_age = current_year - df['year']

    df['mileage_per_year'] = df['mileage_km'] / car_age

    return df


def _create_engine_volume_liters(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df['engine_volume_liters'] = df['volume_cm3'] / 1000

    return df


def _drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df = df.drop(columns=['volume_cm3'])

    return df


def _create_brend_model(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df['brend_model'] = df['make'] + ' ' + df['model']

    return df



LUXURY_BRANDS = [
    "bentley",
    "rolls-royce",
    "maserati",
    "porsche",
    "ferrari",
    "lamborghini",
    "aston-martin"
]


def _create_is_luxury_brand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_luxury_brand"] = df["make"].isin(LUXURY_BRANDS).astype(int)
    return df


def _create_is_electric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_electric"] = (df["fuel_type"] == "electrocar").astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:

    df_features = (
        df
        .pipe(_create_mileage_per_year)
        .pipe(_create_engine_volume_liters)
        .pipe(_drop_unnecessary_columns)
        .pipe(_create_brend_model)
        .pipe(_create_is_luxury_brand)
        .pipe(_create_is_electric)
        .reset_index(drop=True)
    )

    return df_features


CLEANED_DATA_PATH = "data/cars_cleaned.csv"
FEATURES_DATA_PATH = "data/cars_cleaned_with_features.csv"

def main() -> None:

    """Load cleaned data, build features, and save the feature-engineered dataset."""
    print("Loading cleaned dataset...")

    df_cleaned = pd.read_csv(CLEANED_DATA_PATH)

    print("Building features...")

    df_features = build_features(df_cleaned)

    print("Saving feature-engineered dataset...")

    df_features.to_csv(FEATURES_DATA_PATH, index=False)

    print(f"Feature-engineered dataset saved to: {FEATURES_DATA_PATH}")


if __name__ == "__main__":
    main()

