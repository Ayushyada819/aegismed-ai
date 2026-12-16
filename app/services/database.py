import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "aegismed_analytics.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS diagnostic_logs (
            case_id TEXT PRIMARY KEY,
            timestamp TEXT,
            primary_finding TEXT,
            confidence REAL,
            icd10_code TEXT,
            claim_risk TEXT,
            latency_ms REAL
        )
    """)
    conn.commit()
    conn.close()

def log_case_to_db(case_id: str, finding: str, confidence: float, icd10_code: str, claim_risk: str, latency_ms: float):
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO diagnostic_logs 
        (case_id, timestamp, primary_finding, confidence, icd10_code, claim_risk, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        case_id,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        finding,
        round(confidence * 100, 1),
        icd10_code,
        claim_risk,
        round(latency_ms, 1)
    ))
    conn.commit()
    conn.close()

def fetch_all_cases_df() -> pd.DataFrame:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM diagnostic_logs ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def run_custom_sql(query: str) -> pd.DataFrame:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df
