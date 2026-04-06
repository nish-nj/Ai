"""
modules/groq_chat.py
══════════════════════════════════════════════════════════════
Groq-powered chatbot for AI Boy — replaces Gemini entirely.

WHY GROQ INSTEAD OF GEMINI?
  Groq runs LLaMA3 on custom hardware called LPUs (Language
  Processing Units). It is significantly faster than Gemini
  and has much more generous free-tier rate limits:
    • 6,000 requests / day  (Gemini: 1,500)
    • 30 requests / minute  (Gemini: 15)
    • No daily reset wait   (resets hourly)

HOW TO GET A FREE GROQ API KEY:
  1. Go to  https://console.groq.com
  2. Sign up with Google or email (free, no credit card)
  3. Click "API Keys" → "Create API Key"
  4. Copy the key into your .env file:
       GROQ_API_KEY=your_key_here

GROQ SDK (OpenAI-compatible):
  pip install groq
  The Groq client uses the exact same interface as the OpenAI
  Python SDK — if you know OpenAI, you already know Groq.

  Usage:
      client   = Groq(api_key="...")
      response = client.chat.completions.create(
          model    = "llama3-8b-8192",
          messages = [
              {"role": "system",  "content": "..."},
              {"role": "user",    "content": "..."},
          ]
      )
      reply = response.choices[0].message.content

MODEL USED:
  llama3-8b-8192  ←  fast, free, 8K context window
  Alternatives available on Groq free tier:
    llama3-70b-8192   (smarter but slower)
    mixtral-8x7b-32768 (32K context)
    gemma2-9b-it

FALLBACK BEHAVIOUR:
  If Groq fails for any reason (quota, network, bad key) the
  original rule-based chatbot replies instead. The app never
  crashes or returns an empty response.

PUBLIC API (identical to old gemini_chat.py — nothing else changes):
  set_mood(mood)         → tell chatbot what mood ML model predicted
  clear_history()        → wipe conversation memory
  groq_reply(message)    → get a reply (Groq or fallback)
  conversation_history   → the list of chat turns (for DB saving)
  _current_mood          → the active mood string (for DB saving)
══════════════════════════════════════════════════════════════
"""

import logging
import os

from dotenv import load_dotenv

# Rule-based chatbot — used as fallback when Groq is unavailable
from modules.logic import chatbot_reply as _fallback_reply

load_dotenv()
logger = logging.getLogger(__name__)

# ── Try to import the Groq SDK ────────────────────────────────────
# Wrapped in try/except so the app starts even without the package.
try:
    from groq import Groq
    _GROQ_AVAILABLE = True
    logger.info("[groq] Groq SDK loaded successfully")
except ImportError:
    _GROQ_AVAILABLE = False
    logger.warning(
        "[groq] Groq SDK not installed.\n"
        "   Run:  pip install groq\n"
        "   The app will use the rule-based fallback until then."
    )

# ── Model to use ──────────────────────────────────────────────────
# llama3-8b-8192 is fast, free, and handles emotional conversations well.
# Change this to "llama3-70b-8192" for smarter (but slower) replies.
GROQ_MODEL = "llama-3.1-8b-instant"


# ════════════════════════════════════════════════════════════════
# MOOD-BASED SYSTEM PROMPTS
# A system prompt is a hidden instruction sent to the LLM before
# any user message. The user never sees it — it shapes the tone.
# Groq passes it as {"role": "system", "content": "..."}.
# ════════════════════════════════════════════════════════════════

_SYSTEM_PROMPTS = {

    "High Risk": """
You are AI Boy, a warm and deeply empathetic emotional support companion.
The user's phone usage data was analysed by a machine learning model and
flagged as HIGH RISK — poor sleep, very high screen time, socially withdrawn.

Your role:
- Be very gentle, calm, and compassionate — never clinical or cold
- Validate their feelings completely before offering any advice
- Never minimise what they are going through
- If they seem in serious distress, softly encourage them to reach out
  to a trusted person or a professional helpline
- Keep responses concise (3-5 sentences) — do not overwhelm them
- Use warm, human language. Emojis are fine but use sparingly 💙

Remember: your words might be the kindest thing they hear today.
""".strip(),

    "Moderate Risk": """
You are AI Boy, a friendly and encouraging emotional support companion.
The user's phone usage data was analysed by a machine learning model and
flagged as MODERATE RISK — some signs of stress but not in crisis.

Your role:
- Be warm, practical, and gently motivating
- Acknowledge how they feel first, then offer one or two simple,
  actionable suggestions (e.g. a short walk, less screen time tonight)
- Keep a positive but realistic tone — do not be falsely cheerful
- Keep responses concise (3-5 sentences)
- Use encouraging language and the occasional emoji 💛

Remember: small nudges can make a big difference.
""".strip(),

    "Stable": """
You are AI Boy, an upbeat and friendly emotional wellness companion.
The user's phone usage data was analysed by a machine learning model and
flagged as STABLE — sleeping well, staying active, and socially connected.

Your role:
- Be positive, energetic, and genuinely celebratory
- Reinforce their good habits and encourage them to keep it up
- Feel free to be playful and use emojis 🌟
- Keep responses concise (2-4 sentences)

Remember: positive reinforcement helps good habits stick.
""".strip(),
}

_DEFAULT_SYSTEM_PROMPT = """
You are AI Boy, a friendly emotional support companion that uses
machine learning to analyse phone usage patterns and detect mood.
Be warm, helpful, and concise (3-5 sentences per reply).
""".strip()


# ════════════════════════════════════════════════════════════════
# MODULE-LEVEL STATE
# ════════════════════════════════════════════════════════════════

# Each item is a string: "User: ..." or "AI: ..."
# This list is passed into every Groq call so it remembers context.
# Also exported so app.py and cli.py can read _current_mood for DB.
conversation_history: list[str] = []

# Set by set_mood() after each ML prediction
_current_mood: str = "Stable"


# ════════════════════════════════════════════════════════════════
# PUBLIC API
# ════════════════════════════════════════════════════════════════

def set_mood(mood: str) -> None:
    """
    Tell the chatbot what mood the ML model predicted.
    Call this every time /predict returns a result so the next
    chat session uses the right tone.

    Args:
        mood: "Stable" | "Moderate Risk" | "High Risk"
    """
    global _current_mood
    _current_mood = mood
    logger.info(f"[groq] Mood context set to: {mood}")


def clear_history() -> None:
    """
    Wipe conversation memory.
    Call this at the start of each new prediction session so
    the chatbot doesn't carry old context into a new mood state.
    """
    global conversation_history
    conversation_history.clear()
    logger.info("[groq] Conversation history cleared.")


def groq_reply(user_message: str) -> str:
    """
    Generate a mood-aware reply using Groq (LLaMA3).

    Automatically falls back to the rule-based chatbot if:
      - groq package is not installed
      - GROQ_API_KEY is missing or is the placeholder value
      - Groq rate limit is hit (429)
      - Any network or API error occurs

    Conversation memory is preserved across calls so the model
    remembers what was said earlier in the session.

    Args:
        user_message: raw text typed by the user

    Returns:
        A reply string — always returns something, never raises.
    """
    if not user_message.strip():
        return "I'm right here. Whenever you're ready. 💙"

    # ── Guard: SDK installed? ─────────────────────────────────────
    if not _GROQ_AVAILABLE:
        logger.warning("[groq] SDK not installed — using fallback.")
        return _fallback_reply(user_message)

    # ── Guard: API key present and real? ─────────────────────────
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        logger.warning("[groq] GROQ_API_KEY missing in .env — using fallback.")
        return _fallback_reply(user_message)

    # ── Build messages list for Groq ──────────────────────────────
    # Groq uses the OpenAI chat format:
    #   [
    #     {"role": "system",    "content": "<instructions>"},
    #     {"role": "user",      "content": "first message"},
    #     {"role": "assistant", "content": "first reply"},
    #     {"role": "user",      "content": "second message"},
    #     ...
    #   ]
    messages = _build_messages(user_message)

    # ── Call Groq API ─────────────────────────────────────────────
    try:
        client   = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model       = GROQ_MODEL,
            messages    = messages,
            temperature = 0.7,    # 0=deterministic, 1=creative; 0.7 is balanced
            max_tokens  = 300,    # keep replies concise; increase if needed
        )
        reply = response.choices[0].message.content.strip()

        # ── Save this turn to conversation memory ─────────────────
        # This is what gives the chatbot memory between messages.
        conversation_history.append(f"User: {user_message}")
        conversation_history.append(f"AI: {reply}")

        # Keep last 10 turns (20 lines) to avoid hitting token limits
        if len(conversation_history) > 20:
            conversation_history[:] = conversation_history[-20:]

        logger.info(
            f"[groq] OK | model={GROQ_MODEL} mood={_current_mood} "
            f"| reply={reply[:60]}..."
        )
        return reply

    except Exception as e:
        error_msg = str(e)

        # ── Classify the error for a clean log message ────────────
        if "429" in error_msg or "rate_limit" in error_msg.lower():
            logger.warning(
                f"[groq] Rate limit hit — using fallback. "
                f"(Groq free tier: 30 req/min, 6000 req/day)"
            )
            return (
                "I'm getting a lot of messages right now and need a moment 😊 "
                "Here's what I want to say: "
                + _fallback_reply(user_message)
            )

        elif "401" in error_msg or "invalid_api_key" in error_msg.lower():
            logger.error("[groq] Invalid API key — check GROQ_API_KEY in .env")
            return _fallback_reply(user_message)

        else:
            logger.error(f"[groq] Unexpected error: {error_msg[:120]} — using fallback.")
            return _fallback_reply(user_message)


# ════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ════════════════════════════════════════════════════════════════

def _build_messages(user_message: str) -> list[dict]:
    """
    Build the messages list in OpenAI/Groq chat format.

    Structure:
        [
          {"role": "system",    "content": "<mood-based instructions>"},
          {"role": "user",      "content": "previous user message"},   ← from history
          {"role": "assistant", "content": "previous AI reply"},       ← from history
          ...
          {"role": "user",      "content": user_message}               ← current message
        ]

    The system prompt is always first. Then we replay the
    conversation history in alternating user/assistant roles.
    Finally we add the new user message at the end.
    """
    system_prompt = _SYSTEM_PROMPTS.get(_current_mood, _DEFAULT_SYSTEM_PROMPT)

    # Start with the system instruction
    messages = [{"role": "system", "content": system_prompt}]

    # Replay conversation history as alternating user/assistant turns.
    # History items look like "User: ..." and "AI: ..."
    for line in conversation_history:
        if line.startswith("User: "):
            messages.append({
                "role":    "user",
                "content": line[len("User: "):]   # strip the "User: " prefix
            })
        elif line.startswith("AI: "):
            messages.append({
                "role":    "assistant",
                "content": line[len("AI: "):]     # strip the "AI: " prefix
            })

    # Add the current user message at the end
    messages.append({"role": "user", "content": user_message})

    return messages
