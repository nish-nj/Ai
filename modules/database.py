"""
modules/database.py
══════════════════════════════════════════════════════════════
MySQL database layer for AI Boy.

WHAT THIS FILE DOES:
  - Connects to MySQL using credentials from your .env file
  - Creates the tables automatically if they don't exist yet
    (so you never have to run schema.sql manually)
  - Provides four clean functions used by the rest of the app:
      connect_to_db()           → returns a live connection
      insert_prediction()       → saves one ML prediction row
      insert_chat_message()     → saves one chat exchange row
      fetch_recent_history()    → returns last N predictions
      fetch_trend()             → mood trend from DB records

BEGINNER NOTE — what is a "connection"?
  A connection is like a phone call to the database. You open it,
  do your work (INSERT / SELECT), then close it. We open and close
  one connection per operation to keep things simple and safe.

FALLBACK BEHAVIOUR:
  If MySQL is not available (not installed, wrong password, etc.)
  every function logs a warning and returns a safe default value.
  The ML prediction and chatbot will NEVER crash because of the DB.

ENV VARIABLES NEEDED in your .env file:
  DB_HOST      = localhost
  DB_PORT      = 3306
  DB_NAME      = aiboy
  DB_USER      = root
  DB_PASSWORD  = your_mysql_password_here
══════════════════════════════════════════════════════════════
"""

import logging
import os
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Try to import mysql-connector-python ─────────────────────────
# Wrapped in try/except so the app still runs even if the package
# isn't installed yet.
try:
    import mysql.connector
    from mysql.connector import Error as MySQLError
    _MYSQL_AVAILABLE = True
except ImportError:
    _MYSQL_AVAILABLE = False
    logger.warning(
        "[db] mysql-connector-python not installed.\n"
        "   Run:  pip install mysql-connector-python\n"
        "   The app will use JSON fallback until then."
    )

# Mood score used for trend detection (higher = worse)
MOOD_SCORE = {
    "Stable":        0,
    "Moderate Risk": 1,
    "High Risk":     2,
}


# ════════════════════════════════════════════════════════════════
# CONNECT
# ════════════════════════════════════════════════════════════════

def connect_to_db():
    """
    Open and return a MySQL connection using .env credentials.

    Returns:
        mysql.connector.connection object on success.
        None if connection fails (missing package, wrong password, etc.)

    Usage:
        conn = connect_to_db()
        if conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            conn.close()
    """
    if not _MYSQL_AVAILABLE:
        return None

    # Read credentials from environment / .env file
    host     = os.getenv("DB_HOST",     "localhost")
    port     = int(os.getenv("DB_PORT", "3306"))
    database = os.getenv("DB_NAME",     "aiboy")
    user     = os.getenv("DB_USER",     "root")
    password = os.getenv("DB_PASSWORD", "")

    # Guard: password placeholder not replaced yet
    if password in ("", "your_mysql_password_here"):
        logger.warning(
            "[db] DB_PASSWORD is empty or placeholder in .env. "
            "Set it to your real MySQL password."
        )
        return None

    try:
        conn = mysql.connector.connect(
            host            = host,
            port            = port,
            database        = database,
            user            = user,
            password        = password,
            connection_timeout = 5,      # don't hang for 30s if MySQL is down
            autocommit      = False,     # we commit manually after each write
        )
        logger.debug(f"[db] Connected to MySQL at {host}:{port}/{database}")
        return conn

    except MySQLError as e:
        logger.warning(f"[db] Could not connect to MySQL: {e}")
        return None


# ════════════════════════════════════════════════════════════════
# AUTO-CREATE TABLES
# Called once at app startup. Safe to call multiple times —
# CREATE TABLE IF NOT EXISTS never fails on an existing table.
# ════════════════════════════════════════════════════════════════

# SQL to create the predictions table
_CREATE_PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (
    id                 INT          AUTO_INCREMENT PRIMARY KEY,
    timestamp          DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    sleep_hours        FLOAT        NOT NULL,
    screen_time        FLOAT        NOT NULL,
    unlock_count       INT          NOT NULL,
    social_interaction INT          NOT NULL,
    activity_level     INT          NOT NULL,
    predicted_mood     VARCHAR(20)  NOT NULL,
    confidence         FLOAT        NOT NULL,
    INDEX idx_ts (timestamp)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# SQL to create the chat_history table
_CREATE_CHAT_HISTORY = """
CREATE TABLE IF NOT EXISTS chat_history (
    id            INT          AUTO_INCREMENT PRIMARY KEY,
    timestamp     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    user_message  TEXT         NOT NULL,
    ai_response   TEXT         NOT NULL,
    mood          VARCHAR(20)  NOT NULL DEFAULT 'Unknown',
    INDEX idx_ts (timestamp)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


def init_db() -> bool:
    """
    Create the database tables if they don't already exist.
    Call this once when the app starts.

    Returns:
        True  — tables exist / were created successfully
        False — MySQL not available or connection failed
    """
    conn = connect_to_db()
    if not conn:
        logger.warning("[db] init_db skipped — no DB connection.")
        return False

    try:
        cursor = conn.cursor()
        cursor.execute(_CREATE_PREDICTIONS)
        cursor.execute(_CREATE_CHAT_HISTORY)
        conn.commit()
        logger.info("[db] Tables verified / created: predictions, chat_history")
        return True
    except MySQLError as e:
        logger.error(f"[db] init_db failed: {e}")
        return False
    finally:
        # Always close the connection — even if an error occurred
        conn.close()


# ════════════════════════════════════════════════════════════════
# INSERT PREDICTION
# ════════════════════════════════════════════════════════════════

def insert_prediction(inputs: dict, predicted_mood: str, confidence: float) -> bool:
    """
    Save one ML prediction to the predictions table.

    Args:
        inputs:         dict with SleepHours, ScreenTime, UnlockCount,
                        SocialInteraction, ActivityLevel
        predicted_mood: "Stable" | "Moderate Risk" | "High Risk"
        confidence:     model confidence score between 0.0 and 1.0

    Returns:
        True on success, False on any error.

    Example:
        insert_prediction(
            inputs = {"SleepHours": 4.5, "ScreenTime": 9.0,
                      "UnlockCount": 130, "SocialInteraction": 2,
                      "ActivityLevel": 1},
            predicted_mood = "High Risk",
            confidence     = 0.81
        )
    """
    conn = connect_to_db()
    if not conn:
        return False

    sql = """
        INSERT INTO predictions
            (sleep_hours, screen_time, unlock_count,
             social_interaction, activity_level,
             predicted_mood, confidence)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s)
    """
    # Values must be in the same order as the column list above
    values = (
        float(inputs.get("SleepHours",        0)),
        float(inputs.get("ScreenTime",         0)),
        int  (inputs.get("UnlockCount",        0)),
        int  (inputs.get("SocialInteraction",  0)),
        int  (inputs.get("ActivityLevel",      0)),
        str  (predicted_mood),
        float(confidence),
    )

    try:
        cursor = conn.cursor()
        cursor.execute(sql, values)
        conn.commit()
        logger.info(f"[db] Saved prediction: {predicted_mood} (conf={confidence:.0%})")
        return True
    except MySQLError as e:
        logger.error(f"[db] insert_prediction failed: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()


# ════════════════════════════════════════════════════════════════
# INSERT CHAT MESSAGE
# ════════════════════════════════════════════════════════════════

def insert_chat_message(user_message: str, ai_response: str, mood: str) -> bool:
    """
    Save one chat exchange to the chat_history table.

    Args:
        user_message: what the user typed
        ai_response:  what AI Boy replied
        mood:         the active predicted mood at the time
                      ("Stable" / "Moderate Risk" / "High Risk")

    Returns:
        True on success, False on any error.

    Example:
        insert_chat_message(
            user_message = "I feel really anxious",
            ai_response  = "Take a deep breath with me...",
            mood         = "High Risk"
        )
    """
    conn = connect_to_db()
    if not conn:
        return False

    sql = """
        INSERT INTO chat_history (user_message, ai_response, mood)
        VALUES (%s, %s, %s)
    """
    try:
        cursor = conn.cursor()
        cursor.execute(sql, (user_message, ai_response, mood))
        conn.commit()
        logger.info(f"[db] Saved chat message (mood={mood})")
        return True
    except MySQLError as e:
        logger.error(f"[db] insert_chat_message failed: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()


# ════════════════════════════════════════════════════════════════
# FETCH RECENT HISTORY
# Returns prediction rows formatted the same way the old JSON did,
# so the rest of the code (app.py routes, frontend) needs no changes.
# ════════════════════════════════════════════════════════════════

def fetch_recent_history(limit: int = 5) -> list:
    """
    Return the most recent predictions from MySQL, newest first.

    Args:
        limit: how many rows to return (default 5)

    Returns:
        List of dicts matching the old JSON format:
        [
          {
            "timestamp":  "2026-04-03 19:08:35",
            "prediction": "High Risk",
            "confidence": 0.81,
            "inputs": {
              "SleepHours": 4.5, "ScreenTime": 9.0,
              "UnlockCount": 130, "SocialInteraction": 2,
              "ActivityLevel": 1
            },
            "probabilities": {}    ← empty; not stored in DB
          },
          ...
        ]

    Returns [] if MySQL is unavailable.
    """
    conn = connect_to_db()
    if not conn:
        return []

    sql = """
        SELECT timestamp, sleep_hours, screen_time, unlock_count,
               social_interaction, activity_level,
               predicted_mood, confidence
        FROM   predictions
        ORDER  BY timestamp DESC
        LIMIT  %s
    """
    try:
        cursor = conn.cursor(dictionary=True)   # rows come back as dicts
        cursor.execute(sql, (limit,))
        rows = cursor.fetchall()

        # Re-shape each row to match the format the frontend already expects
        result = []
        for row in rows:
            ts = row["timestamp"]
            # Convert datetime object to string if needed
            if isinstance(ts, datetime):
                ts = ts.strftime("%Y-%m-%d %H:%M:%S")

            result.append({
                "timestamp":     ts,
                "prediction":    row["predicted_mood"],
                "confidence":    row["confidence"],
                "inputs": {
                    "SleepHours":        row["sleep_hours"],
                    "ScreenTime":        row["screen_time"],
                    "UnlockCount":       row["unlock_count"],
                    "SocialInteraction": row["social_interaction"],
                    "ActivityLevel":     row["activity_level"],
                },
                "probabilities": {},   # not stored in DB — placeholder
            })

        logger.info(f"[db] Fetched {len(result)} recent predictions")
        return result

    except MySQLError as e:
        logger.error(f"[db] fetch_recent_history failed: {e}")
        return []
    finally:
        conn.close()


# ════════════════════════════════════════════════════════════════
# TREND DETECTION FROM DATABASE
# Uses SQL ORDER BY + LIMIT to get recent moods, then applies
# the same scoring logic as the old JSON-based version.
# ════════════════════════════════════════════════════════════════

def fetch_trend(window: int = 3) -> dict:
    """
    Detect mood trend from the last `window` predictions in MySQL.

    Scoring: Stable=0, Moderate Risk=1, High Risk=2
    Worsening: scores go up over the window
    Improving: scores go down over the window

    Args:
        window: number of recent predictions to analyse (default 3)

    Returns:
        {
          "trend":   "worsening" | "improving" | "stable" | "not_enough_data",
          "message": human-readable string,
          "scores":  [list of mood scores, oldest first],
          "count":   total predictions in DB
        }

    Returns not_enough_data if MySQL is unavailable.
    """
    conn = connect_to_db()
    if not conn:
        return {
            "trend":   "not_enough_data",
            "message": "Database not connected.",
            "scores":  [],
            "count":   0,
        }

    try:
        cursor = conn.cursor(dictionary=True)

        # Get total count
        cursor.execute("SELECT COUNT(*) AS total FROM predictions")
        total = cursor.fetchone()["total"]

        if total < window:
            return {
                "trend":   "not_enough_data",
                "message": f"Need at least {window} predictions to detect a trend.",
                "scores":  [],
                "count":   total,
            }

        # Fetch last `window` predictions, newest first, then reverse
        cursor.execute(
            "SELECT predicted_mood FROM predictions "
            "ORDER BY timestamp DESC LIMIT %s",
            (window,)
        )
        rows   = cursor.fetchall()
        rows.reverse()    # oldest first so we read the trend left → right

        scores = [MOOD_SCORE.get(r["predicted_mood"], 0) for r in rows]

        # Worsening: every step >= previous AND last > first
        is_worsening = (
            all(scores[i] <= scores[i + 1] for i in range(len(scores) - 1))
            and scores[-1] > scores[0]
        )
        # Improving: every step <= previous AND last < first
        is_improving = (
            all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
            and scores[-1] < scores[0]
        )

        if is_worsening:
            trend   = "worsening"
            message = (
                f"⚠️ Your mood has been declining over the last "
                f"{window} entries. AI Boy is here for you 💙"
            )
        elif is_improving:
            trend   = "improving"
            message = (
                f"📈 Great progress! Your mood has been improving "
                f"over the last {window} entries 🌟"
            )
        else:
            trend   = "stable"
            message = f"Your mood has been fairly consistent over the last {window} entries."

        logger.info(f"[db] Trend over last {window}: {trend} | scores={scores}")
        return {
            "trend":   trend,
            "message": message,
            "scores":  scores,
            "count":   total,
        }

    except MySQLError as e:
        logger.error(f"[db] fetch_trend failed: {e}")
        return {
            "trend":   "not_enough_data",
            "message": "Could not read trend from database.",
            "scores":  [],
            "count":   0,
        }
    finally:
        conn.close()
