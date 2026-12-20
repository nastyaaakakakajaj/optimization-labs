from pathlib import Path
import pandas as pd
from config import DATA_URL, DATA_PATH


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading public customer-support dataset...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(p, index=False)
    else:
        df = pd.read_csv(p)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = {"ticket_type", "ticket_subject", "ticket_description", "ticket_status", "ticket_priority", "first_response_time", "time_to_resolution"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    drop_cols = [c for c in ["customer_name", "customer_email", "ticket_id", "customer_age", "customer_gender", "product_purchased", "date_of_purchase"] if c in df]
    df = df.drop(columns=drop_cols)
    for c in ["first_response_time", "time_to_resolution", "customer_satisfaction_rating"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ticket_subject"] = df["ticket_subject"].fillna("").astype(str)
    df["ticket_description"] = df["ticket_description"].fillna("").astype(str)
    df["text"] = (df["ticket_subject"] + " " + df["ticket_description"]).str.strip()
    return df
