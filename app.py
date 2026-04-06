"""
app.py — AI Boy Web Application Entry Point
══════════════════════════════════════════════════════════════
HOW TO RUN:
    pip install -r requirements.txt
    python app.py
    → open http://localhost:5000

PROJECT STRUCTURE:
    app.py                  ← You are here (Flask routes)
    modules/
        dataset.py          ← Synthetic data generation
        model.py            ← ML model (train / predict)
        history.py          ← Prediction history & trends
        logic.py            ← Decision engine + chatbot
    templates/index.html    ← Single-page frontend
    data/                   ← Auto-created: CSV, model, history
    logs/                   ← Auto-created: app.log

INTERVIEW TALKING POINT:
    "I split the project into four focused modules so each part
     can be tested and swapped independently. The Flask layer
     only handles HTTP concerns — all business logic lives in
     modules/. Logging is configured centrally so every layer
     writes to the same rotating log file."
══════════════════════════════════════════════════════════════
"""

import logging
import logging.handlers
import os

from flask import Flask, jsonify, render_template, request

from modules.database import init_db, insert_chat_message
from modules.dataset import load_or_generate
from modules.history import add_entry, detect_trend, get_recent
from modules.logic import chatbot_reply, get_insights, make_decision
from modules.model import MoodPredictor
from modules.groq_chat import groq_reply, set_mood, clear_history as clear_chat_history

# ══════════════════════════════════════════════════════════════
# LOGGING SETUP
# Writes to both the console (INFO) and logs/app.log (DEBUG).
# RotatingFileHandler caps the file at 1 MB and keeps 3 backups.
# ══════════════════════════════════════════════════════════════
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),                         # console
        logging.handlers.RotatingFileHandler(           # file
            os.path.join("logs", "app.log"),
            maxBytes=1_000_000,
            backupCount=3,
        ),
    ],
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
# FLASK APP
# ══════════════════════════════════════════════════════════════
app = Flask(__name__)


# ══════════════════════════════════════════════════════════════
# ONE-TIME STARTUP: load dataset → train/load model
# This runs before the first request is served.
# ══════════════════════════════════════════════════════════════
logger.info("=" * 60)
logger.info("AI Boy starting up...")

# ── Init database (creates tables if they don't exist yet) ────────
# This is safe to call even if MySQL is not configured —
# it logs a warning and continues using JSON fallback.
_db_ready = init_db()
logger.info(f"Database: {'MySQL ✓' if _db_ready else 'JSON fallback (MySQL not configured)'}")

_df        = load_or_generate()         # generate 800-row CSV if needed
predictor  = MoodPredictor()
predictor.load_or_train(_df)            # load pickle or train fresh

logger.info(
    f"Model ready — accuracy={predictor.accuracy:.1%}  "
    f"CV={predictor.cv_mean:.1%}±{predictor.cv_std:.1%}"
)
logger.info("=" * 60)


# ══════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the single-page frontend."""
    return render_template("index.html")


# ── POST /predict ─────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Run a mood prediction for the submitted feature values.

    Request JSON:
        {
          "SleepHours":        float  (3–10),
          "ScreenTime":        float  (1–12),
          "UnlockCount":       int    (10–200),
          "SocialInteraction": int    (0–10),
          "ActivityLevel":     int    (0–10)
        }

    Response JSON:
        {
          "prediction":    str,
          "probabilities": {label: float},
          "confidence":    float,
          "decision":      {action, urgency, message, response_type},
          "insights":      [{label, value, status, tip}],
          "trend":         {trend, message, scores, count}
        }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON."}), 400

    # ── Input validation ──────────────────────────────────────────
    try:
        user_input = {
            "SleepHours":        float(data["SleepHours"]),
            "ScreenTime":        float(data["ScreenTime"]),
            "UnlockCount":       int(data["UnlockCount"]),
            "SocialInteraction": int(data["SocialInteraction"]),
            "ActivityLevel":     int(data["ActivityLevel"]),
        }
    except (KeyError, ValueError, TypeError) as e:
        logger.warning(f"[api] Bad /predict input: {e}")
        return jsonify({"error": f"Invalid input: {e}"}), 400

    # ── Prediction ────────────────────────────────────────────────
    try:
        result   = predictor.predict(user_input)
        decision = make_decision(result)
        insights = get_insights(user_input)
    except Exception as e:
        logger.error(f"[api] Prediction error: {e}", exc_info=True)
        return jsonify({"error": "Prediction failed. Please try again."}), 500

    # ── Save to history, then read back trend ─────────────────────
    try:
        add_entry(
            inputs        = user_input,
            prediction    = result["prediction"],
            confidence    = result["confidence"],
            probabilities = result["probabilities"],
        )
        trend = detect_trend(window=3)
    except Exception as e:
        # History failure must NOT break the main prediction response
        logger.error(f"[api] History error: {e}", exc_info=True)
        trend = {"trend": "not_enough_data", "message": "", "scores": [], "count": 0}

    # ── Tell Groq chatbot the current mood so it adapts its tone ──
    # Also reset conversation so each prediction starts a fresh chat
    set_mood(result["prediction"])
    clear_chat_history()

    return jsonify({
        "prediction":    result["prediction"],
        "probabilities": result["probabilities"],
        "confidence":    result["confidence"],
        "decision":      decision,
        "insights":      insights,
        "trend":         trend,
    })


# ── GET /history ──────────────────────────────────────────────────
@app.route("/history", methods=["GET"])
def history():
    """
    Return the last 5 predictions (newest first).

    Response JSON:
        {
          "entries": [ {timestamp, inputs, prediction,
                        confidence, probabilities}, ... ],
          "trend":   {trend, message, scores, count}
        }
    """
    try:
        entries = get_recent(5)
        trend   = detect_trend(window=3)
        return jsonify({"entries": entries, "trend": trend})
    except Exception as e:
        logger.error(f"[api] /history error: {e}", exc_info=True)
        return jsonify({"error": "Could not load history."}), 500


# ── POST /chat ────────────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    """
    Groq/LLaMA3-powered empathetic chatbot.
    Falls back to rule-based chatbot if API key is missing or call fails.
    Every exchange is saved to the chat_history DB table.

    Request JSON:
        { "message": str }

    Response JSON:
        { "reply": str, "engine": "groq" | "fallback" }
    """
    data    = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()

    try:
        reply = groq_reply(message)

        # Detect which engine actually answered
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        engine  = "groq" if (api_key and api_key != "your_groq_api_key_here") else "fallback"

        # ── Save this exchange to the database ────────────────────
        try:
            from modules.groq_chat import _current_mood
            insert_chat_message(
                user_message = message,
                ai_response  = reply,
                mood         = _current_mood,
            )
        except Exception as db_err:
            logger.warning(f"[api] chat DB save skipped: {db_err}")

        logger.info(f"[api] /chat engine={engine}")
        return jsonify({"reply": reply, "engine": engine})

    except Exception as e:
        logger.error(f"[api] /chat error: {e}", exc_info=True)
        return jsonify({"reply": "I'm here for you. 💙", "engine": "fallback"}), 200


# ── GET /model-info ───────────────────────────────────────────────
@app.route("/model-info", methods=["GET"])
def model_info():
    """
    Return model training metadata — useful for the UI stats panel
    and for debugging in interviews.

    Response JSON:
        {
          "accuracy":           float,
          "cv_mean":            float,
          "cv_std":             float,
          "feature_importance": {feature: float},
          "classes":            [str]
        }
    """
    return jsonify({
        "accuracy":           predictor.accuracy,
        "cv_mean":            predictor.cv_mean,
        "cv_std":             predictor.cv_std,
        "feature_importance": predictor.feature_importance,
        "classes":            predictor.classes_,
    })


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n💙 AI Boy Web App")
    print("🌐 Open: http://localhost:5000\n")
    # debug=False in production; set debug=True for development
    app.run(debug=True, port=5000)
