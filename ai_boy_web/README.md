# 🤖 AI Boy — Web App

Mood Detection & Emotional Support, converted from a terminal app to a Flask web application.

---

## 📁 Project Structure

```
ai_boy_web/
├── app.py                  ← Flask backend (API + model)
├── requirements.txt        ← Python dependencies
└── templates/
    └── index.html          ← Frontend (HTML + CSS + JS)
```

---

## 🚀 How to Run (Step-by-Step)

### Step 1 — Make sure Python is installed

Open your terminal and check:
```bash
python --version
```
You need Python 3.8 or higher. If not installed, download from https://python.org

---

### Step 2 — Navigate to the project folder

```bash
cd ai_boy_web
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs Flask, scikit-learn, pandas, and numpy.

---

### Step 4 — Run the app

```bash
python app.py
```

You will see:
```
💙 AI Boy Web App starting...
🤖 Training model...
✅ Model trained! Accuracy: 100.0%
🌐 Open your browser at: http://localhost:5000
```

---

### Step 5 — Open the browser

Go to: **http://localhost:5000**

You'll see the AI Boy web interface with sliders for all 5 inputs.

---

## 🌐 API Endpoints

### `POST /predict`
Accepts JSON, returns prediction.

**Request body:**
```json
{
  "SleepHours": 7.5,
  "ScreenTime": 4.2,
  "UnlockCount": 45,
  "SocialInteraction": 8,
  "ActivityLevel": 7
}
```

**Response:**
```json
{
  "prediction": "Stable",
  "probabilities": {
    "High Risk": 0.02,
    "Moderate Risk": 0.05,
    "Stable": 0.93
  },
  "confidence": 0.93,
  "decision": {
    "action": "SHOW_POSITIVE",
    "urgency": "NONE",
    "message": "You're doing great today! AI Boy is proud of you 🌟",
    "response_type": "celebration"
  },
  "insights": [...]
}
```

### `POST /chat`
Accepts a message, returns a chatbot reply.

**Request body:**
```json
{ "message": "I feel anxious today" }
```

**Response:**
```json
{ "reply": "Take a deep breath with me. Inhale slowly... hold... exhale. 🌬️" }
```

---

## ❓ Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: flask` | Run `pip install -r requirements.txt` |
| Port 5000 in use | Change `app.run(port=5001)` in `app.py` |
| Page not loading | Make sure `python app.py` is still running |
| Model accuracy issues | Delete `mood_model.pkl` and restart; it will retrain |
