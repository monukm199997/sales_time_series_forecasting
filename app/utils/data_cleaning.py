# data_cleaning.py
import pandas as pd
import numpy as np

def calc_qty(row):
    try:
        qty = float(row["quantity"]) if pd.notna(row["quantity"]) else 0
        uom = int(row["uom"]) if pd.notna(row["uom"]) else 1
        upc = float(row["upc"]) if pd.notna(row["upc"]) else 1

        if uom in [1, 3]:
            return qty / upc if upc != 0 else qty
        elif uom in [2, 4]:
            return qty
        else:
            return qty
    except Exception:
        return 0

def basic_cleaning(df):
    # Apply your cleaning steps
    df = df.copy()
    df["quantity"] = df.apply(calc_qty, axis=1)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df = df[df["quantity"].astype(float) > 0]
    # fill upc mode if exists
    if "upc" in df.columns and df["upc"].dropna().size > 0:
        df["upc"] = df["upc"].fillna(df["upc"].mode().iloc[0])
    df = df.dropna()
    df.drop_duplicates(inplace=True)
    df["item_name"] = df["item_name"].astype(str).str.strip().str.lower()
    # rename for Prophet training
    df = df.rename(columns={"invoice_date": "ds", "quantity": "y"})
    return df

def prepare_item(df):
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce").fillna(0)
    return df.groupby(["item_category", "item_name", "ds"]).agg({"y": "sum"}).reset_index()
