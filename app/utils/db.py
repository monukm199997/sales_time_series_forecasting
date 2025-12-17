# db.py
import os
from sqlalchemy import create_engine, text
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # optional .env support

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "harissDB")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "root")

DB_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(DB_URL, pool_pre_ping=True)

def fetch_recent_sales(years=2):
    """
    Fetch ~last `years` of sales aggregated per invoice_date and item.
    Returns DataFrame with columns: invoice_date, depot_name, item_name, item_category, depot_region, uom, upc, depot_area, item_total, quantity
    """
    query = f'''
    SELECT 
        invoice_date::date AS invoice_date,
        item_name,
        item_category,
        uom,
        upc,
        sum(quantity::numeric) AS quantity
    FROM master_report
    WHERE invoice_date::date >= CURRENT_DATE - INTERVAL '{years} years'
    GROUP BY invoice_date, item_name, item_category,uom, upc;
    '''
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    return df
