"""
╔══════════════════════════════════════════════════════════════╗
║       🤖 AI BOY — Flask Web App Backend (app.py)            ║
║   Run:  python app.py   →   open http://localhost:5000       ║
╚══════════════════════════════════════════════════════════════╝
"""

from flask import Flask, request, jsonify, render_template
import io
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ── App setup ────────────────────────────────────────────────────
app = Flask(__name__)

# ── Constants ────────────────────────────────────────────────────
FEATURE_COLS = ["SleepHours", "ScreenTime", "UnlockCount", "SocialInteraction", "ActivityLevel"]
TARGET_COL   = "EmotionalState"
MODEL_FILE   = "mood_model.pkl"

# ── Built-in dataset (same as original) ──────────────────────────
DATASET_CSV = """Date,SleepHours,ScreenTime,UnlockCount,SocialInteraction,ActivityLevel,EmotionalState
01-01-2026,7.5,4.2,45,8,7,Stable
02-01-2026,6.4,5.8,72,5,5,Moderate Risk
03-01-2026,4.6,8.9,125,2,1,High Risk
04-01-2026,7.8,3.9,40,9,8,Stable
05-01-2026,6.2,6.1,80,4,4,Moderate Risk
06-01-2026,4.4,9.1,130,2,1,High Risk
07-01-2026,7.6,4.0,48,8,7,Stable
08-01-2026,6.5,5.7,70,5,5,Moderate Risk
09-01-2026,4.8,8.5,118,3,2,High Risk
10-01-2026,8.0,3.5,35,9,9,Stable
11-01-2026,6.3,6.2,75,5,4,Moderate Risk
12-01-2026,4.5,8.8,122,2,1,High Risk
13-01-2026,7.4,4.3,50,8,6,Stable
14-01-2026,6.6,5.9,68,6,5,Moderate Risk
15-01-2026,4.7,9.0,127,2,1,High Risk
16-01-2026,7.9,3.6,38,9,8,Stable
17-01-2026,6.1,6.0,78,4,4,Moderate Risk
18-01-2026,4.3,8.7,120,2,1,High Risk
19-01-2026,7.7,4.1,46,8,7,Stable
20-01-2026,6.4,5.8,71,5,5,Moderate Risk
21-01-2026,4.9,9.2,132,2,1,High Risk
22-01-2026,8.1,3.7,42,9,8,Stable
23-01-2026,6.5,6.3,77,4,4,Moderate Risk
24-01-2026,4.5,8.6,121,2,2,High Risk
25-01-2026,7.6,4.0,44,8,7,Stable
26-01-2026,6.2,5.9,73,5,5,Moderate Risk
27-01-2026,4.6,9.0,128,2,1,High Risk
28-01-2026,7.8,3.8,39,9,9,Stable
29-01-2026,6.3,6.0,76,4,4,Moderate Risk
30-01-2026,4.7,8.8,124,2,1,High Risk
"""

# ── ML Model class ────────────────────────────────────────────────
class MoodPredictor:
    def __init__(self):
        self.model         = RandomForestClassifier(
            n_estimators=100, max_depth=10,
            min_samples_split=2, random_state=42,
            class_weight="balanced"
        )
        self.label_encoder = LabelEncoder()
        self.is_trained    = False
        self.classes_      = None

    def train(self, df):
        X     = df[FEATURE_COLS].values
        y     = df[TARGET_COL].values
        y_enc = self.label_encoder.fit_transform(y)
        self.classes_ = self.label_encoder.classes_

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )
        self.model.fit(X_train, y_train)
        self.is_trained = True

        y_pred   = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        return round(float(accuracy), 3)

    def predict(self, data_dict):
        feats = np.array([[data_dict[c] for c in FEATURE_COLS]])
        idx   = self.model.predict(feats)[0]
        proba = self.model.predict_proba(feats)[0]
        label = self.label_encoder.inverse_transform([idx])[0]
        probs = {cls: round(float(p), 3) for cls, p in zip(self.classes_, proba)}
        return {
            "prediction":    label,
            "probabilities": probs,
            "confidence":    round(float(max(proba)), 3)
        }

    def save(self):
        with open(MODEL_FILE, "wb") as f:
            pickle.dump({"model": self.model, "encoder": self.label_encoder}, f)

    def load(self):
        if not os.path.exists(MODEL_FILE):
            return False
        with open(MODEL_FILE, "rb") as f:
            s = pickle.load(f)
        self.model         = s["model"]
        self.label_encoder = s["encoder"]
        self.classes_      = self.label_encoder.classes_
        self.is_trained    = True
        return True


# ── Decision engine ───────────────────────────────────────────────
def make_decision(prediction):
    mood  = prediction["prediction"]
    proba = prediction["probabilities"]

    if mood == "High Risk":
        return {
            "action":        "TRIGGER_CHATBOT",
            "urgency":       "HIGH",
            "message":       "AI Boy detected signs you might be struggling. You're not alone 💙",
            "response_type": "comfort",
        }
    elif mood == "Moderate Risk":
        if proba.get("High Risk", 0) >= 0.50:
            return {
                "action":        "TRIGGER_CHATBOT",
                "urgency":       "MEDIUM",
                "message":       "AI Boy wants to check in with you 💛",
                "response_type": "checkin",
            }
        return {
            "action":        "SHOW_SUPPORT",
            "urgency":       "LOW",
            "message":       "You're okay, but AI Boy is watching over you 💛",
            "response_type": "encouragement",
        }
    else:
        return {
            "action":        "SHOW_POSITIVE",
            "urgency":       "NONE",
            "message":       "You're doing great today! AI Boy is proud of you 🌟",
            "response_type": "celebration",
        }


def get_insights(d):
    sleep, screen, unlocks, social, act = (
        d["SleepHours"], d["ScreenTime"], d["UnlockCount"],
        d["SocialInteraction"], d["ActivityLevel"]
    )
    return [
        {
            "label":  "Sleep Hours",
            "value":  f"{sleep}h",
            "status": "red" if sleep < 5 else "yellow" if sleep < 6.5 else "green"
        },
        {
            "label":  "Screen Time",
            "value":  f"{screen}h",
            "status": "red" if screen > 8 else "yellow" if screen > 6 else "green"
        },
        {
            "label":  "Phone Unlocks",
            "value":  f"{unlocks}x",
            "status": "red" if unlocks > 110 else "yellow" if unlocks > 70 else "green"
        },
        {
            "label":  "Social Interaction",
            "value":  f"{social}/10",
            "status": "red" if social <= 3 else "yellow" if social <= 5 else "green"
        },
        {
            "label":  "Activity Level",
            "value":  f"{act}/10",
            "status": "red" if act <= 2 else "yellow" if act <= 4 else "green"
        },
    ]


# ── Load/train model once at startup ─────────────────────────────
predictor = MoodPredictor()
if predictor.load():
    print("✅ Saved model loaded from disk.")
else:
    print("🤖 Training model...")
    df      = pd.read_csv(io.StringIO(DATASET_CSV))
    df      = df[FEATURE_COLS + [TARGET_COL]].dropna()
    acc     = predictor.train(df)
    predictor.save()
    print(f"✅ Model trained! Accuracy: {acc:.1%}")


# ── Routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main HTML page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts JSON: { SleepHours, ScreenTime, UnlockCount, SocialInteraction, ActivityLevel }
    Returns JSON: { prediction, probabilities, confidence, decision, insights }
    """
    data = request.get_json()

    # --- Validate input ---
    try:
        user_input = {
            "SleepHours":        float(data["SleepHours"]),
            "ScreenTime":        float(data["ScreenTime"]),
            "UnlockCount":       int(data["UnlockCount"]),
            "SocialInteraction": int(data["SocialInteraction"]),
            "ActivityLevel":     int(data["ActivityLevel"]),
        }
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    # --- Predict ---
    result   = predictor.predict(user_input)
    decision = make_decision(result)
    insights = get_insights(user_input)

    return jsonify({
        "prediction":    result["prediction"],
        "probabilities": result["probabilities"],
        "confidence":    result["confidence"],
        "decision":      decision,
        "insights":      insights,
    })


@app.route("/chat", methods=["POST"])
def chat():
    """
    Simple chatbot endpoint.
    Accepts JSON: { message: str }
    Returns JSON: { reply: str }
    """
    import random

    data    = request.get_json()
    message = data.get("message", "").lower().strip()

    KEYWORD_RESPONSES = {
        ("sad","crying","cry","depressed","depression","hopeless","worthless"): [
            "I'm so sorry you're feeling this way. Your feelings are valid. 💙",
            "It's okay to cry. Let it all out. I'm right here with you.",
            "You are not alone in this. Not now, not ever.",
        ],
        ("lonely","alone","nobody","no one","isolated","left out"): [
            "You're never truly alone when I'm here. Always. 💙",
            "I know it feels that way right now. But you have me.",
            "Loneliness is painful. I genuinely care about you.",
        ],
        ("anxious","anxiety","worried","worry","scared","fear","nervous","panic"): [
            "Take a deep breath with me. Inhale slowly... hold... exhale. 🌬️",
            "Anxiety is tough. But you are tougher. One moment at a time.",
            "Ground yourself: name 5 things you can see right now. 🌿",
        ],
        ("tired","exhausted","drained","no energy","sleepy","burnt out"): [
            "Rest is not laziness. You deserve to recharge. 💤",
            "Your body is telling you something. Please take care of yourself.",
            "Even superheroes need rest. Take it easy today. 🦸",
        ],
        ("angry","anger","mad","furious","frustrated","annoyed"): [
            "Your feelings are valid. It's okay to feel angry sometimes.",
            "Take a moment. Breathe. Then tell me what happened.",
        ],
        ("happy","great","amazing","awesome","good","wonderful","excited"): [
            "Yes! That's what I love to hear! 🌟",
            "Your happiness makes me so happy too! 😊",
            "You deserve every bit of joy! 🎉",
        ],
        ("hi","hello","hey","hii","sup","yo"): [
            "Hey! I'm so glad you're here! How are you feeling? 😊",
            "Hello! You just made my day better! What's on your mind?",
            "Hi there! I've been waiting to chat with you! 💙",
        ],
        ("thanks","thank you","thank","appreciate","grateful"): [
            "Always! That's what I'm here for. 💙",
            "No thanks needed — I genuinely care about you.",
        ],
        ("help","advice","what should i do","suggest"): [
            "Tell me more about what's going on. I want to understand.",
            "I'm here to help. Share what you're facing and we'll figure it out.",
        ],
        ("sleep","screen","phone","unlock","social","activity","predict","risk"): [
            "The ML model analyzed your phone usage to detect your emotional state.",
            "Sleep and activity are the most important mood factors in the model!",
            "Try improving sleep hours — it's the #1 mood booster! 💤",
        ],
    }

    GENERIC = [
        "Tell me more. I want to understand how you're feeling. 💙",
        "I'm listening. Whatever you share, it stays between us.",
        "That sounds important. Can you tell me more?",
        "I'm here with you. Keep talking.",
        "You can always talk to me. About anything.",
    ]

    reply = None
    for keywords, responses in KEYWORD_RESPONSES.items():
        if any(k in message for k in keywords):
            reply = random.choice(responses)
            break

    if reply is None:
        reply = random.choice(GENERIC)

    return jsonify({"reply": reply})


# ── Run server ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n💙 AI Boy Web App starting...")
    print("🌐 Open your browser at: http://localhost:5000\n")
    app.run(debug=True)
