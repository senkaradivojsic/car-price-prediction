import re
import pandas as pd
import numpy as np

RAW_DATA_PATH = "data/cars.csv"
CLEANED_DATA_PATH = "data/cars_cleaned.csv"

def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    new_columns = []

    for col in df.columns:
        clean_col = col.strip().lower()

        clean_col = clean_col.replace("(", "_")
        clean_col = clean_col.replace(")", "")
        clean_col = clean_col.replace("-", "_")
        clean_col = clean_col.replace("/", "_")

        clean_col = re.sub(r"\s+", "_", clean_col)
        clean_col = re.sub(r"[^a-z0-9_]", "", clean_col)
        clean_col = re.sub(r"_+", "_", clean_col)
        clean_col = clean_col.strip("_")

        new_columns.append(clean_col)

    df.columns = new_columns

    if "mileage_kilometers" in df.columns:
        df = df.rename(columns={"mileage_kilometers": "mileage_km"})

    return df


def _strip_string_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    text_columns = df.select_dtypes(include=["str"]).columns

    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()

    return df


MISSING_LIKE_VALUES = {
    "",
    " ",
    "nan",
    "NaN",
    "NAN",
    "null",
    "Null",
    "NULL",
    "none",
    "None",
    "NONE",
}


def _replace_missing_like_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df = df.replace(list(MISSING_LIKE_VALUES), pd.NA)

    return df


def _convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    numeric_columns = [
        "priceUSD",
        "year",
        "mileage_km",
        "volume_cm3"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _replace_invalid_mileage(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df.loc[df['mileage_km'] == 9999999, 'mileage_km'] = np.nan

    return df


def _replace_invalid_engine_volume(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df.loc[df["volume_cm3"] > 8000, "volume_cm3"] = np.nan

    return df



def _remove_invalid_years(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df = df[df['year'] != 1910].copy()

    return df



def  _clean_categorical_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    categorical_columns = [
    "make",
    "model",
    "condition",
    "fuel_type",
    "color",
    "transmission",
    "drive_unit",
    "segment",
    ]

    for col in categorical_columns:

        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
            )

    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df = df.drop_duplicates()

    return df



def clean(df: pd.DataFrame) -> pd.DataFrame:

    df_clean = (
        df
        .pipe(_standardize_column_names)
        .pipe(_strip_string_values)
        .pipe(_replace_missing_like_values)
        .pipe(_convert_numeric_columns)
        .pipe(_replace_invalid_mileage)
        .pipe(_replace_invalid_engine_volume)
        .pipe(_remove_invalid_years)
        .pipe(_clean_categorical_values)
        .pipe(_remove_duplicates)
        .reset_index(drop=True)
    )

    return df_clean


def main() -> None:
    """Load raw data, clean it, and save the cleaned dataset."""
    print("Loading raw dataset...")

    df_raw = pd.read_csv(RAW_DATA_PATH)

    print("Cleaning dataset...")

    df_cleaned = clean(df_raw)

    print("Saving cleaned dataset...")

    df_cleaned.to_csv(CLEANED_DATA_PATH, index=False)

    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()

