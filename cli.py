"""
cli.py — AI Boy Terminal Interface
══════════════════════════════════════════════════════════════
Run the full AI Boy experience from the command line.
No browser needed.

HOW TO RUN:
    python cli.py

WHAT IT DOES:
    1. Loads (or trains) the ML model
    2. Asks you to enter your phone usage data
    3. Predicts your mood using the RandomForest model
    4. Opens a Gemini-powered chat session tuned to your mood
    5. Keeps conversation memory across the session

Type  quit  or  exit  to end the session.
══════════════════════════════════════════════════════════════
"""

import os
import sys

# ── Load .env before anything else ───────────────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── Coloured terminal output (works on Mac, Linux, Windows 10+) ──
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
MAGENTA = "\033[95m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"

def c(text, colour):
    return f"{colour}{text}{RESET}"


def banner():
    print(f"""
{CYAN}{BOLD}
  ╔═══════════════════════════════════════════════════════╗
  ║    💙  AI BOY — Mood Detection & Emotional Support    ║
  ║         ML Prediction  •  Gemini-Powered Chat         ║
  ╚═══════════════════════════════════════════════════════╝
{RESET}""")


def section(title):
    print(f"\n{CYAN}{'─'*55}")
    print(f"  {BOLD}{title}{RESET}")
    print(f"{CYAN}{'─'*55}{RESET}")


def get_float(prompt, lo, hi, default):
    """Ask for a float, return default on bad input."""
    try:
        val = float(input(f"  {DIM}{prompt} [{lo}–{hi}, default {default}]:{RESET} ") or default)
        return max(lo, min(hi, val))
    except ValueError:
        print(f"  {YELLOW}⚠ Invalid — using default {default}{RESET}")
        return default


def get_int(prompt, lo, hi, default):
    """Ask for an int, return default on bad input."""
    try:
        val = int(input(f"  {DIM}{prompt} [{lo}–{hi}, default {default}]:{RESET} ") or default)
        return max(lo, min(hi, val))
    except ValueError:
        print(f"  {YELLOW}⚠ Invalid — using default {default}{RESET}")
        return default


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def main():
    banner()

    # ── Step 1: Load the ML model ─────────────────────────────────
    section("🤖 Step 1 — Loading ML Model")
    print(f"\n  {DIM}Importing modules...{RESET}")

    from modules.dataset import load_or_generate
    from modules.model   import MoodPredictor
    from modules.logic   import make_decision, get_insights
    from modules.history import add_entry, detect_trend
    from modules.groq_chat import groq_reply, set_mood, clear_history
    from modules.database import init_db, insert_chat_message

    # Init database (safe if MySQL not configured — uses JSON fallback)
    db_ready = init_db()
    if db_ready:
        print(f"  {GREEN}✅ MySQL connected — saving to database{RESET}")
    else:
        print(f"  {YELLOW}⚠  MySQL not configured — using JSON fallback{RESET}")
        print(f"  {DIM}  (See README to set up MySQL){RESET}")

    df        = load_or_generate()
    predictor = MoodPredictor()
    predictor.load_or_train(df)

    print(f"\n  {GREEN}✅ Model ready!{RESET}")
    print(f"     Test accuracy : {GREEN}{BOLD}{predictor.accuracy:.1%}{RESET}")
    print(f"     CV accuracy   : {GREEN}{predictor.cv_mean:.1%} ± {predictor.cv_std:.1%}{RESET}")

    # Check Groq key
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key and api_key != "your_groq_api_key_here":
        print(f"\n  {GREEN}✅ Groq API key found — chatbot powered by LLaMA3 ✨{RESET}")
        using_groq = True
    else:
        print(f"\n  {YELLOW}⚠  No Groq API key in .env — using built-in rule-based chatbot{RESET}")
        print(f"  {DIM}  (Get a free key at https://console.groq.com){RESET}")
        using_groq = False

    # ── Step 2: Collect phone usage data ─────────────────────────
    section("📱 Step 2 — Your Phone Usage Today")
    print()

    sleep   = get_float("Sleep hours",        3,   10,  7.0)
    screen  = get_float("Screen time (hours)", 1,  12,  5.0)
    unlocks = get_int(  "Phone unlocks today", 10, 200, 60 )
    social  = get_int(  "Social interaction (1–10)", 0, 10, 6)
    activity= get_int(  "Activity level (1–10)",     0, 10, 6)

    user_input = {
        "SleepHours":        sleep,
        "ScreenTime":        screen,
        "UnlockCount":       unlocks,
        "SocialInteraction": social,
        "ActivityLevel":     activity,
    }

    # ── Step 3: Predict mood ──────────────────────────────────────
    section("🔮 Step 3 — Predicting Your Mood")
    result   = predictor.predict(user_input)
    decision = make_decision(result)
    insights = get_insights(user_input)

    mood     = result["prediction"]
    conf     = result["confidence"]
    probs    = result["probabilities"]

    mood_colour = RED if mood == "High Risk" else YELLOW if mood == "Moderate Risk" else GREEN
    mood_emoji  = "😔" if mood == "High Risk" else "😐" if mood == "Moderate Risk" else "😊"

    print(f"\n  🎯 Predicted Mood : {mood_colour}{BOLD}{mood_emoji}  {mood}{RESET}")
    print(f"  📊 Confidence     : {mood_colour}{BOLD}{conf:.0%}{RESET}")

    # Probability bars
    print(f"\n  {BOLD}Class Probabilities:{RESET}")
    bar_colours = {"Stable": GREEN, "Moderate Risk": YELLOW, "High Risk": RED}
    for label in ["Stable", "Moderate Risk", "High Risk"]:
        p   = probs.get(label, 0)
        col = bar_colours[label]
        bar = col + "█" * int(p * 25) + DIM + "░" * (25 - int(p * 25)) + RESET
        print(f"     {label:<18} {bar}  {col}{BOLD}{p:.0%}{RESET}")

    # Insights
    print(f"\n  {BOLD}Data Insights:{RESET}")
    dot_map = {"green": GREEN+"🟢"+RESET, "yellow": YELLOW+"🟡"+RESET, "red": RED+"🔴"+RESET}
    for ins in insights:
        print(f"     {dot_map[ins['status']]}  {ins['label']:<22} {BOLD}{ins['value']:<8}{RESET}  {DIM}{ins['tip']}{RESET}")

    # Decision message
    print(f"\n  {mood_colour}{BOLD}{decision['message']}{RESET}")

    # Save to history
    try:
        add_entry(user_input, mood, conf, probs)
        trend = detect_trend(window=3)
        if trend["trend"] in ("worsening", "improving"):
            print(f"\n  📈 Trend: {trend['message']}")
    except Exception:
        pass

    # ── Step 4: Groq chat session ─────────────────────────────────
    section("💬 Step 4 — Chat with AI Boy (Groq/LLaMA3)")

    # Tell Groq the mood so it adapts its tone
    set_mood(mood)
    clear_history()

    # Opening message based on mood
    openers = {
        "comfort":       "Hey, I noticed you seem quiet today. I'm right here with you. 💙",
        "checkin":       "Hey! How are you doing today? I'm here if you want to talk. 😊",
        "encouragement": "You're doing okay, but I'm keeping an eye on you 💛 Want to chat?",
        "celebration":   "You're doing amazing today! I'm so proud of you! 🌟",
    }
    opening = openers.get(decision["response_type"], "Hey! How are you feeling? 💙")

    engine_tag = f" {DIM}[✨ LLaMA3 via Groq]{RESET}" if using_groq else f" {DIM}[rule-based]{RESET}"

    print(f"\n  {CYAN}{BOLD}🤖 AI Boy{RESET}{engine_tag}: {opening}\n")
    print(f"  {DIM}Type your message and press Enter.")
    print(f"  Type 'quit' or 'exit' to end the session.{RESET}\n")
    print(f"{CYAN}{'─'*55}{RESET}\n")

    # ── Chat loop ─────────────────────────────────────────────────
    while True:
        try:
            user_text = input(f"  {MAGENTA}{BOLD}👤 You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text:
            continue

        if user_text.lower() in ("quit", "exit", "bye", "q"):
            print(f"\n  {CYAN}{BOLD}🤖 AI Boy:{RESET} Take care of yourself. I'll always be here. 💙\n")
            break

        # Get reply — groq_reply() falls back automatically if needed
        reply      = groq_reply(user_text)
        engine_tag = f" {DIM}[✨ LLaMA3 via Groq]{RESET}" if using_groq else f" {DIM}[rule-based]{RESET}"

        print(f"\n  {CYAN}{BOLD}🤖 AI Boy{RESET}{engine_tag}: {reply}\n")

        # Save this exchange to the database
        try:
            from modules.groq_chat import _current_mood
            insert_chat_message(user_text, reply, _current_mood)
        except Exception:
            pass   # never crash the chat loop over a DB write

    print(f"\n{CYAN}{'═'*55}")
    print(f"  💙 Session ended. Take care of yourself.")
    print(f"{'═'*55}{RESET}\n")


if __name__ == "__main__":
    main()
