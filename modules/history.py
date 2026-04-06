"""
modules/history.py
══════════════════════════════════════════════════════════════
Prediction history and trend detection.

STORAGE STRATEGY — MySQL first, JSON fallback:

  ┌─────────────────────────────────────────────────────┐
  │  Is MySQL connected?                                │
  │       YES → read/write MySQL                        │
  │       NO  → fall back to data/history.json silently │
  └─────────────────────────────────────────────────────┘

  This means:
  • If MySQL is set up in .env → full database storage
  • If MySQL is not set up yet → old JSON behaviour, no errors
  • The rest of the app (app.py, cli.py) calls the SAME functions
    either way — they don't need to know which storage is used

PUBLIC API (unchanged from v1 — nothing in app.py needs editing):
    add_entry(inputs, prediction, confidence, probabilities)
    get_recent(n=5)   → list of entries, newest first
    detect_trend(window=3) → trend dict
    clear_history()
══════════════════════════════════════════════════════════════
"""

import json
import logging
import os
from datetime import datetime

from modules.database import (
    insert_prediction,
    fetch_recent_history,
    fetch_trend,
    connect_to_db,
)

logger = logging.getLogger(__name__)

# ── JSON fallback path (used when MySQL is unavailable) ───────────
_JSON_PATH = os.path.join("data", "history.json")

# Mood score for the JSON-based trend fallback
MOOD_SCORE = {
    "Stable":        0,
    "Moderate Risk": 1,
    "High Risk":     2,
}


# ════════════════════════════════════════════════════════════════
# INTERNAL HELPERS — decide which storage to use
# ════════════════════════════════════════════════════════════════

def _db_available() -> bool:
    """Return True if a live MySQL connection can be opened."""
    conn = connect_to_db()
    if conn:
        conn.close()
        return True
    return False


# ── JSON I/O (fallback only) ──────────────────────────────────────

def _json_load() -> list:
    if not os.path.exists(_JSON_PATH):
        return []
    try:
        with open(_JSON_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"[history] JSON read error: {e}")
        return []


def _json_save(records: list) -> None:
    os.makedirs("data", exist_ok=True)
    try:
        with open(_JSON_PATH, "w") as f:
            json.dump(records, f, indent=2)
    except IOError as e:
        logger.error(f"[history] JSON write error: {e}")


# ════════════════════════════════════════════════════════════════
# PUBLIC API
# ════════════════════════════════════════════════════════════════

def add_entry(inputs: dict, prediction: str,
              confidence: float, probabilities: dict) -> None:
    """
    Save one prediction to MySQL (or JSON if MySQL unavailable).

    Args:
        inputs:        {"SleepHours": ..., "ScreenTime": ..., ...}
        prediction:    "Stable" | "Moderate Risk" | "High Risk"
        confidence:    float 0–1
        probabilities: {label: float}  (stored in JSON, not in DB)
    """
    if _db_available():
        # ── MySQL path ────────────────────────────────────────────
        success = insert_prediction(inputs, prediction, confidence)
        if success:
            logger.info(f"[history] Saved to MySQL: {prediction}")
            return
        # insert_prediction already logged the error; fall through to JSON

    # ── JSON fallback path ────────────────────────────────────────
    records = _json_load()
    records.append({
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "inputs":        inputs,
        "prediction":    prediction,
        "confidence":    confidence,
        "probabilities": probabilities,
    })
    _json_save(records)
    logger.info(f"[history] Saved to JSON fallback: {prediction}")


def get_recent(n: int = 5) -> list:
    """
    Return the n most recent predictions, newest first.

    Returns data from MySQL if available, otherwise from JSON.
    The dict format is the same either way so the frontend
    doesn't need to change.

    Args:
        n: number of entries to return

    Returns:
        List of prediction dicts, newest first.
    """
    if _db_available():
        rows = fetch_recent_history(limit=n)
        if rows is not None:
            return rows

    # JSON fallback
    records = _json_load()
    return records[-n:][::-1]


def detect_trend(window: int = 3) -> dict:
    """
    Detect mood trend over the last `window` predictions.

    Uses MySQL query if available, otherwise reads from JSON.
    Returns the same dict shape either way.

    Args:
        window: number of recent predictions to analyse (default 3)

    Returns:
        {
          "trend":   "worsening" | "improving" | "stable" | "not_enough_data",
          "message": str,
          "scores":  [int, ...],
          "count":   int
        }
    """
    if _db_available():
        return fetch_trend(window=window)

    # ── JSON fallback trend detection ─────────────────────────────
    records = _json_load()

    if len(records) < window:
        return {
            "trend":   "not_enough_data",
            "message": f"Need at least {window} predictions to detect a trend.",
            "scores":  [],
            "count":   len(records),
        }

    recent = records[-window:]
    scores = [MOOD_SCORE.get(r["prediction"], 0) for r in recent]

    is_worsening = (
        all(scores[i] <= scores[i + 1] for i in range(len(scores) - 1))
        and scores[-1] > scores[0]
    )
    is_improving = (
        all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
        and scores[-1] < scores[0]
    )

    if is_worsening:
        trend   = "worsening"
        message = f"⚠️ Your mood has been declining over the last {window} entries. AI Boy is here for you 💙"
    elif is_improving:
        trend   = "improving"
        message = f"📈 Great progress! Your mood has been improving over the last {window} entries 🌟"
    else:
        trend   = "stable"
        message = f"Your mood has been fairly consistent over the last {window} entries."

    return {
        "trend":   trend,
        "message": message,
        "scores":  scores,
        "count":   len(records),
    }


def clear_history() -> None:
    """Delete all history. Removes JSON file; MySQL rows stay (use DB tools to clear)."""
    if os.path.exists(_JSON_PATH):
        os.remove(_JSON_PATH)
        logger.info("[history] JSON history cleared.")
