import pandas as pd
from pathlib import Path

def load_dataset(csv_path=None):
    """Load fashion dataset with error handling."""
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent.parent / "data" / "styles.csv"
    else:
        csv_path = Path(csv_path)
    
    try:
        df = pd.read_csv(
            csv_path, 
            on_bad_lines="skip",
            encoding='utf-8'
        )
        required_columns = {"id", "baseColour", "season", "usage", "articleType"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

        df = df.dropna(subset=required_columns).copy()

        # Normalize text columns to lowercase
        for col in ["baseColour", "season", "usage", "articleType"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
        
        if df.empty:
            raise ValueError("Dataset contains no complete recommendation records.")

        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    except pd.errors.ParserError as e:
        raise ValueError(f"Error parsing CSV: {e}")

def apply_filters(df, color="All", season="All", usage="All"):
    """Filter dataset by attributes."""
    filtered = df.copy()
    
    if color != "All" and color.lower() in df["baseColour"].values:
        filtered = filtered[filtered["baseColour"] == color.lower()]
    
    if season != "All" and season.lower() in df["season"].values:
        filtered = filtered[filtered["season"] == season.lower()]
    
    if usage != "All" and usage.lower() in df["usage"].values:
        filtered = filtered[filtered["usage"] == usage.lower()]
    
    return filtered
