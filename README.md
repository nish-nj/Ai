# 🤖 AI Boy v2 — Interview-Ready ML Web App

Mood Detection & Emotional Support, upgraded from a 30-row demo
to a production-ready, modular Flask application with a
**Gemini-powered chatbot** and prediction history tracking.

---

## 🚀 Quick Start (5 commands)

```bash
cd ai_boy_v2

# 1. Install all dependencies
pip install -r requirements.txt

# 2. Set up your Gemini API key
cp .env.example .env
# → Open .env and paste your key (get it free at https://aistudio.google.com/app/apikey)

# 3a. Run the WEB app
python app.py
#    → Open http://localhost:5000

# 3b. OR run the TERMINAL app
python cli.py
```

> **No API key?** The app still works — it falls back to the
> built-in rule-based chatbot automatically. Zero errors.

---

## 📁 Project Structure

```
ai_boy_v2/
│
├── app.py                  ← Flask entry point (web routes)
├── cli.py                  ← Terminal interface (CLI)
├── .env.example            ← Copy → .env, add your Gemini key
├── .env                    ← Your actual key (never commit this)
├── .gitignore
├── requirements.txt
├── README.md
│
├── modules/
│   ├── dataset.py          ← Synthetic data generation (~800 rows)
│   ├── model.py            ← RandomForest: train / save / predict
│   ├── history.py          ← Prediction history + trend detection
│   ├── logic.py            ← Decision engine + rule-based chatbot
│   └── gemini_chat.py      ← ✨ NEW: Gemini chatbot with mood prompting
│
├── templates/
│   └── index.html          ← Full SPA (HTML + CSS + JS)
│
├── data/                   ← Auto-created at runtime
│   ├── mood_dataset.csv
│   ├── mood_model.pkl
│   └── history.json
│
└── logs/
    └── app.log
```

---

## 🔑 Gemini API Key Setup (Step-by-Step)

**Step 1** — Get your free key:
- Go to https://aistudio.google.com/app/apikey
- Sign in with a Google account
- Click **"Create API Key"**
- Copy the key

**Step 2** — Create your `.env` file:
```bash
# Mac / Linux
cp .env.example .env

# Windows
copy .env.example .env
```

**Step 3** — Open `.env` and replace the placeholder:
```
GEMINI_API_KEY=paste_your_actual_key_here
```

**Step 4** — Run the app:
```bash
python app.py        # web interface
python cli.py        # terminal interface
```

That's it. The `python-dotenv` library reads the `.env` file
automatically when the app starts.

---

## ✨ How the Gemini Chatbot Works

### Mood-based prompting
Every time you run a prediction, the result is passed to the chatbot.
Gemini receives a different *system prompt* depending on the mood:

| Mood | Gemini's Tone |
|---|---|
| 🔴 High Risk | Very gentle, calm, validating. Softly suggests professional help if needed |
| 🟡 Moderate Risk | Warm and practical. Offers one or two actionable suggestions |
| 🟢 Stable | Upbeat and celebratory. Reinforces good habits |

### Conversation memory
```python
# Every turn is saved to a list
conversation_history.append(f"User: {user_message}")
conversation_history.append(f"AI: {reply}")

# The full history is included in every Gemini prompt:
# "[system prompt]
#
#  Conversation so far:
#  User: I feel tired
#  AI:   Rest is so important...
#
#  User: <new message>"
```
This gives Gemini context about what was said earlier — it won't
forget the conversation mid-session.

### Graceful fallback
```
API key present + SDK installed  →  Gemini replies
API key missing                  →  rule-based chatbot replies
Gemini call fails (network etc)  →  rule-based chatbot replies
SDK not installed                →  rule-based chatbot replies
```
The app **never crashes** due to the chatbot.

---

## 🆕 What Changed from v1

| Feature | v1 | v2 |
|---|---|---|
| Dataset | 30 hardcoded rows | 800-row synthetic CSV with noise |
| Accuracy | 100% (unrealistic) | ~82% CV (realistic) |
| Chatbot | Rule-based keywords | ✨ Gemini LLM + rule fallback |
| Mood prompting | ❌ | ✅ Different tone per mood |
| Conversation memory | ❌ | ✅ Full session history |
| API key security | ❌ | ✅ `.env` + `python-dotenv` |
| Prediction history | ❌ | ✅ Last 5 with timestamps |
| Trend detection | ❌ | ✅ Worsening / Improving |
| Logging | `print()` | `logging` + rotating file |
| CLI interface | Terminal only | ✅ `cli.py` terminal + web |

---

## 🌐 API Reference

### `POST /predict`
```json
{ "SleepHours": 4.5, "ScreenTime": 9.0, "UnlockCount": 130,
  "SocialInteraction": 2, "ActivityLevel": 1 }
```
Returns: `prediction, probabilities, confidence, decision, insights, trend`

### `POST /chat`
```json
{ "message": "I feel really anxious today" }
```
Returns: `{ "reply": "...", "engine": "gemini" | "fallback" }`

### `GET /history`
Returns last 5 predictions + trend analysis.

### `GET /model-info`
Returns accuracy, CV score, feature importance.

---

## 💬 Interview Talking Points

**"How did you integrate Gemini without breaking existing code?"**
> "I created a new module, `gemini_chat.py`, with a single public
> function `gemini_reply()`. I only changed two places in `app.py`:
> the import line and the `/chat` route body. The ML pipeline, history,
> and decision engine were completely untouched. This is the Open/Closed
> Principle — open for extension, closed for modification."

**"How does the mood-based prompting work?"**
> "Each mood maps to a different system prompt — a hidden instruction
> sent to Gemini before any user message. High Risk gets a very gentle,
> crisis-aware tone. Moderate Risk gets practical suggestions. Stable
> gets positive reinforcement. The user never sees the system prompt;
> it just shapes how Gemini responds."

**"How do you keep the API key secure?"**
> "It lives in a `.env` file that's excluded by `.gitignore`, so it
> never touches version control. `python-dotenv` reads it into
> `os.environ` at startup. Any collaborator just copies `.env.example`,
> fills in their own key, and runs the app."

**"What happens if the Gemini API call fails?"**
> "The `gemini_reply()` function wraps the API call in a try/except.
> On any failure — network error, quota exceeded, missing key — it
> calls the original `chatbot_reply()` from `logic.py` and returns
> that instead. The user gets a response no matter what."

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: dotenv` | `pip install python-dotenv` |
| `ModuleNotFoundError: google.generativeai` | `pip install google-generativeai` |
| Chatbot not using Gemini | Check `.env` has a real key, not the placeholder |
| `RESOURCE_EXHAUSTED` from Gemini | Free-tier quota hit; wait a minute or upgrade |
| Port 5000 in use | Change `app.run(port=5001)` in `app.py` |
| Want to retrain | Delete `data/mood_model.pkl` and restart |
| Want fresh history | Delete `data/history.json` |

---

## 📁 Project Structure

```
ai_boy_v2/
│
├── app.py                  ← Flask entry point (routes only)
│
├── modules/
│   ├── dataset.py          ← Synthetic data generation (~800 rows)
│   ├── model.py            ← RandomForest: train / save / predict
│   ├── history.py          ← Prediction history + trend detection
│   └── logic.py            ← Decision engine + chatbot responses
│
├── templates/
│   └── index.html          ← Full SPA (HTML + CSS + JS)
│
├── data/                   ← Auto-created at runtime
│   ├── mood_dataset.csv    ← Generated synthetic dataset
│   ├── mood_model.pkl      ← Trained model (pickle)
│   └── history.json        ← Prediction history log
│
├── logs/
│   └── app.log             ← Rotating log file
│
└── requirements.txt
```

---

## 🆕 What Changed from v1

| Feature | v1 | v2 |
|---|---|---|
| Dataset | 30 hardcoded rows | 800-row synthetic CSV with noise |
| Accuracy | 100% (unrealistic) | 75–88% (realistic) |
| Code structure | Single `app.py` | 4 focused modules |
| Prediction history | ❌ | ✅ Last 5 shown with timestamps |
| Trend detection | ❌ | ✅ Worsening / Improving / Stable |
| Logging | `print()` | `logging` + rotating file |
| Error handling | Minimal | Try/except on every layer |
| Model info UI | ❌ | ✅ Accuracy, CV score, feature importance |

---

## 🌐 API Reference

### `POST /predict`
Run a mood prediction.

**Request:**
```json
{
  "SleepHours": 4.5,
  "ScreenTime": 9.0,
  "UnlockCount": 130,
  "SocialInteraction": 2,
  "ActivityLevel": 1
}
```

**Response:**
```json
{
  "prediction":    "High Risk",
  "confidence":    0.81,
  "probabilities": {"High Risk": 0.81, "Moderate Risk": 0.14, "Stable": 0.05},
  "decision":      {"urgency": "HIGH", "message": "...", "response_type": "comfort"},
  "insights":      [{"label": "Sleep Hours", "value": "4.5h", "status": "red", "tip": "..."}],
  "trend":         {"trend": "worsening", "message": "...", "scores": [0, 1, 2], "count": 5}
}
```

### `GET /history`
Returns last 5 predictions + trend.

### `POST /chat`
```json
{ "message": "I feel anxious" }
→ { "reply": "Take a deep breath with me..." }
```

### `GET /model-info`
Returns accuracy, CV score, feature importance.

---

## 🧠 How Trend Detection Works

Each mood is scored: `Stable=0`, `Moderate Risk=1`, `High Risk=2`.

The last 3 entries are checked:
- **Worsening**: scores are non-decreasing AND last > first
  → `"⚠️ Your mood has been declining over the last 3 entries"`
- **Improving**: scores are non-increasing AND last < first
  → `"📈 Great progress! Your mood has been improving"`
- **Stable**: otherwise

---

## 📊 Why Accuracy is Now Realistic

The v1 dataset had 30 perfectly-spaced rows with zero overlap between
classes — the model just memorised them.

v2 generates ~800 rows using Gaussian sampling around class centres,
then adds a second pass of random noise to blur the decision boundary.
This creates genuinely ambiguous cases where, say, someone sleeping 6h
with moderate screen time could be either Stable or Moderate Risk.
Result: ~80% test accuracy and ~78% CV accuracy — much more honest.

---

## 💬 Interview Talking Points

**"Describe your project architecture."**
> "I used a modular Flask backend with four dedicated modules:
> dataset generation, the ML model, prediction history, and business
> logic. The Flask layer only handles HTTP — all intelligence lives in
> modules/. This means I can swap RandomForest for XGBoost, or replace
> the JSON history file with a database, without touching any routes."

**"Why was your original accuracy 100%?"**
> "The original dataset had only 30 rows with perfectly separated
> classes — no noise or overlap. The model just memorised them. I
> fixed this by generating 800 synthetic rows using Gaussian sampling
> around realistic class profiles, then adding a second noise pass to
> blur decision boundaries. Accuracy dropped to ~80%, which is far
> more credible."

**"How does trend detection work?"**
> "Each mood is mapped to a severity score: Stable=0, Moderate=1,
> High Risk=2. I look at the last three predictions and check if
> scores are monotonically increasing. If they are, I flag it as
> worsening. It's simple but effective for a first version — a proper
> production system would use time-weighted scoring."

**"How would you scale this?"**
> "Four changes: replace the JSON history file with SQLite or Postgres;
> replace pickle with MLflow for model versioning; add a /retrain
> endpoint so the model refreshes without a restart; and serve the app
> with Gunicorn + Nginx instead of Flask's dev server."

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| Port 5000 in use | Change `app.run(port=5001)` in `app.py` |
| Want to retrain | Delete `data/mood_model.pkl` and restart |
| Want fresh history | Delete `data/history.json` |
| See detailed logs | Check `logs/app.log` |
