"""
modules/logic.py
══════════════════════════════════════════════════════════════
Decision engine + chatbot response logic.

Kept separate from model.py so the "what should we do with
the prediction?" layer can be updated independently of the ML.
══════════════════════════════════════════════════════════════
"""

import random
import logging

logger = logging.getLogger(__name__)


# ── Decision engine ───────────────────────────────────────────────

def make_decision(prediction: dict) -> dict:
    """
    Turn a model prediction into an actionable UI decision.

    Args:
        prediction: {prediction, probabilities, confidence}

    Returns:
        {action, urgency, message, response_type}
    """
    mood  = prediction["prediction"]
    proba = prediction["probabilities"]

    if mood == "High Risk":
        decision = {
            "action":        "TRIGGER_CHATBOT",
            "urgency":       "HIGH",
            "message":       "AI Boy detected signs you might be struggling. You're not alone 💙",
            "response_type": "comfort",
        }
    elif mood == "Moderate Risk":
        # Escalate to comfort if High Risk probability is significant
        if proba.get("High Risk", 0) >= 0.45:
            decision = {
                "action":        "TRIGGER_CHATBOT",
                "urgency":       "MEDIUM",
                "message":       "AI Boy wants to check in with you 💛",
                "response_type": "checkin",
            }
        else:
            decision = {
                "action":        "SHOW_SUPPORT",
                "urgency":       "LOW",
                "message":       "You're okay, but AI Boy is watching over you 💛",
                "response_type": "encouragement",
            }
    else:
        decision = {
            "action":        "SHOW_POSITIVE",
            "urgency":       "NONE",
            "message":       "You're doing great today! AI Boy is proud of you 🌟",
            "response_type": "celebration",
        }

    logger.info(f"[logic] Decision: urgency={decision['urgency']} action={decision['action']}")
    return decision


# ── Insights helper ───────────────────────────────────────────────

def get_insights(d: dict) -> list:
    """
    Return colour-coded health signals for each input feature.

    Returns list of {label, value, status} dicts.
    status is one of: "green" | "yellow" | "red"
    """
    sleep, screen, unlocks, social, act = (
        d["SleepHours"], d["ScreenTime"], d["UnlockCount"],
        d["SocialInteraction"], d["ActivityLevel"]
    )
    return [
        {
            "label":  "Sleep Hours",
            "value":  f"{sleep}h",
            "status": "red" if sleep < 5 else "yellow" if sleep < 6.5 else "green",
            "tip":    "Aim for 7–9 hours of sleep."
        },
        {
            "label":  "Screen Time",
            "value":  f"{screen}h",
            "status": "red" if screen > 8 else "yellow" if screen > 6 else "green",
            "tip":    "Try to keep screen time under 6 hours."
        },
        {
            "label":  "Phone Unlocks",
            "value":  f"{unlocks}×",
            "status": "red" if unlocks > 110 else "yellow" if unlocks > 70 else "green",
            "tip":    "Over 100 unlocks/day signals compulsive checking."
        },
        {
            "label":  "Social Interaction",
            "value":  f"{social}/10",
            "status": "red" if social <= 3 else "yellow" if social <= 5 else "green",
            "tip":    "Human connection is the strongest mood protector."
        },
        {
            "label":  "Activity Level",
            "value":  f"{act}/10",
            "status": "red" if act <= 2 else "yellow" if act <= 4 else "green",
            "tip":    "Even a 20-minute walk lifts mood significantly."
        },
    ]


# ── Chatbot ───────────────────────────────────────────────────────

# Keyword → responses mapping
_KEYWORD_RESPONSES: dict[tuple, list] = {
    ("sad","crying","cry","depressed","depression","hopeless","worthless"): [
        "I'm so sorry you're feeling this way. Your feelings are valid. 💙",
        "It's okay to cry. Let it all out. I'm right here with you.",
        "You are not alone in this. Not now, not ever.",
        "This feeling won't last forever. I promise.",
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
    ("tired","exhausted","drained","no energy","sleepy","burnt out","burnout"): [
        "Rest is not laziness. You deserve to recharge. 💤",
        "Your body is telling you something. Please take care of yourself.",
        "Even superheroes need rest. Take it easy today. 🦸",
    ],
    ("angry","anger","mad","furious","frustrated","annoyed"): [
        "Your feelings are valid. It's okay to feel angry sometimes.",
        "Take a moment. Breathe. Then tell me what happened.",
        "Anger is a signal that something matters to you. What's going on?",
    ],
    ("happy","great","amazing","awesome","good","wonderful","excited","love"): [
        "Yes! That's what I love to hear! 🌟",
        "Your happiness makes me so happy too! 😊",
        "You deserve every bit of joy! 🎉",
    ],
    ("hi","hello","hey","hii","helo","sup","yo"): [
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
        "I'm here to help. Share what you're facing and we'll figure it out together.",
    ],
    ("sleep","screen","phone","unlock","social","activity","predict","model","risk","accuracy"): [
        "The ML model analysed your phone usage to detect your emotional state.",
        "Sleep and activity are the top mood predictors in the model.",
        "Try improving sleep hours — it's the #1 mood booster! 💤",
    ],
    ("history","trend","last","previous","entry","entries","record"): [
        "You can see your last 5 predictions in the History section above! 📊",
        "The trend tracker watches for mood changes over your last 3 entries.",
        "Consistent data helps the trend detector work better — keep logging! 💙",
    ],
}

_GENERIC = [
    "Tell me more. I want to understand how you're feeling. 💙",
    "I'm listening. Whatever you share, it stays between us.",
    "That sounds important. Can you tell me more?",
    "I'm here with you. Keep talking.",
    "You can always talk to me. About anything.",
    "I hear you. What else is on your mind?",
]


def chatbot_reply(message: str) -> str:
    """
    Return an empathetic reply for the given user message.

    Args:
        message: raw user text (will be lowercased internally)

    Returns:
        Reply string.
    """
    text = message.lower().strip()
    if not text:
        return "I'm right here. Whenever you're ready. 💙"

    for keywords, responses in _KEYWORD_RESPONSES.items():
        if any(k in text for k in keywords):
            reply = random.choice(responses)
            logger.info(f"[chatbot] Keyword match → {reply[:40]}...")
            return reply

    reply = random.choice(_GENERIC)
    logger.info(f"[chatbot] Generic reply → {reply[:40]}...")
    return reply
