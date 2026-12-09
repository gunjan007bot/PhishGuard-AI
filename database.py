
import sqlite3
from pathlib import Path
from datetime import datetime

# Database location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "phishguard.db"


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp TEXT NOT NULL,

                classification TEXT NOT NULL,

                phishing_score REAL NOT NULL,

                indicators TEXT NOT NULL

            )
        """)


def save_analysis(classification, phishing_score, indicators):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO analysis_history
            (timestamp, classification, phishing_score, indicators)

            VALUES (?, ?, ?, ?)
        """, (
            timestamp,
            classification,
            round(float(phishing_score), 2),
            ", ".join(indicators)
        ))


def get_history():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                timestamp AS Timestamp,
                classification AS Classification,
                phishing_score AS "Phishing Score (%)",
                indicators AS Indicators

            FROM analysis_history

            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def clear_history():

    with get_connection() as connection:

        connection.execute("""
            DELETE FROM analysis_history
        """)
