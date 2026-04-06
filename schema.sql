-- ═══════════════════════════════════════════════════════════════
-- AI Boy — MySQL Database Schema
-- ═══════════════════════════════════════════════════════════════
--
-- HOW TO RUN THIS FILE:
--   Option A (MySQL command line):
--       mysql -u root -p < schema.sql
--
--   Option B (paste into MySQL Workbench or DBeaver)
--
--   Option C (run line by line in the MySQL shell):
--       mysql -u root -p
--       source /path/to/ai_boy_v2/schema.sql
-- ═══════════════════════════════════════════════════════════════


-- Step 1: Create the database (skip if it already exists)
CREATE DATABASE IF NOT EXISTS aiboy
    CHARACTER SET utf8mb4        -- supports emojis and all Unicode
    COLLATE utf8mb4_unicode_ci;

-- Step 2: Switch to our database
USE aiboy;


-- ─────────────────────────────────────────────────────────────────
-- TABLE: predictions
-- One row per mood prediction made by the ML model.
-- ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id                  INT           AUTO_INCREMENT PRIMARY KEY,
    timestamp           DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- The 5 phone-usage features fed into the ML model
    sleep_hours         FLOAT         NOT NULL,
    screen_time         FLOAT         NOT NULL,
    unlock_count        INT           NOT NULL,
    social_interaction  INT           NOT NULL,
    activity_level      INT           NOT NULL,

    -- ML output
    predicted_mood      VARCHAR(20)   NOT NULL,   -- "Stable" / "Moderate Risk" / "High Risk"
    confidence          FLOAT         NOT NULL,   -- 0.0 – 1.0

    -- Index on timestamp so ORDER BY timestamp DESC is fast
    INDEX idx_timestamp (timestamp)
);


-- ─────────────────────────────────────────────────────────────────
-- TABLE: chat_history
-- One row per chatbot message exchange (user message + AI reply).
-- ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_history (
    id              INT           AUTO_INCREMENT PRIMARY KEY,
    timestamp       DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    user_message    TEXT          NOT NULL,
    ai_response     TEXT          NOT NULL,

    -- The predicted mood that was active when this chat happened
    -- e.g. "High Risk" — helps with analysis later
    mood            VARCHAR(20)   NOT NULL DEFAULT 'Unknown',

    INDEX idx_timestamp (timestamp)
);


-- ─────────────────────────────────────────────────────────────────
-- EXAMPLE QUERIES (for learning / debugging)
-- ─────────────────────────────────────────────────────────────────

-- See last 5 predictions:
-- SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 5;

-- Count predictions per mood:
-- SELECT predicted_mood, COUNT(*) AS total
-- FROM predictions
-- GROUP BY predicted_mood;

-- See last 10 chat messages:
-- SELECT timestamp, mood, LEFT(user_message,50), LEFT(ai_response,50)
-- FROM chat_history
-- ORDER BY timestamp DESC
-- LIMIT 10;

-- Trend detection — last 3 moods in order:
-- SELECT predicted_mood, timestamp
-- FROM predictions
-- ORDER BY timestamp DESC
-- LIMIT 3;

-- Average confidence per mood:
-- SELECT predicted_mood, ROUND(AVG(confidence)*100, 1) AS avg_confidence_pct
-- FROM predictions
-- GROUP BY predicted_mood;

-- Chat messages during High Risk sessions:
-- SELECT * FROM chat_history
-- WHERE mood = 'High Risk'
-- ORDER BY timestamp DESC;
