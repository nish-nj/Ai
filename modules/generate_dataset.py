"""
generate_dataset.py
────────────────────────────────────────────────────────────────
Generates a realistic synthetic dataset for AI Boy mood detection.

Run standalone:  python generate_dataset.py
Output:          data/mood_dataset.csv  (~800 records)

Design decisions:
  - Three mood classes: Stable / Moderate Risk / High Risk
  - Gaussian noise added to every feature so boundary cases exist
  - Class balance enforced (~33% each) for fair model training
  - Feature ranges mirror real phone-usage patterns
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────────────
np.random.seed(42)

# ── How many rows per class ──────────────────────────────────────
N_PER_CLASS = 267          # ≈ 800 total, roughly balanced

# ── Noise standard deviations (controls how "messy" data is) ────
NOISE = {
    "SleepHours":        0.6,
    "ScreenTime":        0.7,
    "UnlockCount":       12,
    "SocialInteraction": 1.2,
    "ActivityLevel":     1.2,
}

def _clamp(arr, lo, hi):
    """Keep values inside realistic physical bounds."""
    return np.clip(arr, lo, hi)

def generate_class(n, profile, label):
    """
    Build n rows for one mood class using a Gaussian around `profile`.

    profile is a dict:  feature_name -> (mean, std)
    label   is the string class label.
    """
    rows = {}
    for feat, (mu, sigma) in profile.items():
        raw = np.random.normal(mu, sigma, n)
        rows[feat] = raw
    df = pd.DataFrame(rows)
    df["EmotionalState"] = label
    return df


# ── Class profiles ───────────────────────────────────────────────
# Each tuple is (mean, within-class std). Noise is applied on top.

STABLE_PROFILE = {
    "SleepHours":        (7.6,  0.5),
    "ScreenTime":        (3.8,  0.6),
    "UnlockCount":       (42,   8  ),
    "SocialInteraction": (8.0,  1.0),
    "ActivityLevel":     (7.5,  1.0),
}

MODERATE_PROFILE = {
    "SleepHours":        (6.3,  0.5),
    "ScreenTime":        (6.0,  0.7),
    "UnlockCount":       (75,   10 ),
    "SocialInteraction": (4.8,  1.2),
    "ActivityLevel":     (4.5,  1.0),
}

HIGH_RISK_PROFILE = {
    "SleepHours":        (4.6,  0.5),
    "ScreenTime":        (8.8,  0.8),
    "UnlockCount":       (122,  12 ),
    "SocialInteraction": (2.2,  1.0),
    "ActivityLevel":     (1.8,  0.8),
}


def add_global_noise(df):
    """Add a second pass of random noise to blur class boundaries."""
    num_cols = ["SleepHours","ScreenTime","UnlockCount","SocialInteraction","ActivityLevel"]
    for col in num_cols:
        df[col] += np.random.normal(0, NOISE[col], len(df))
    return df


def enforce_bounds(df):
    """Clip features to physically meaningful ranges."""
    df["SleepHours"]        = _clamp(df["SleepHours"],        3.0, 10.0)
    df["ScreenTime"]        = _clamp(df["ScreenTime"],         1.0, 12.0)
    df["UnlockCount"]       = _clamp(df["UnlockCount"],        10,  200 ).round().astype(int)
    df["SocialInteraction"] = _clamp(df["SocialInteraction"],  0,   10  ).round().astype(int)
    df["ActivityLevel"]     = _clamp(df["ActivityLevel"],      0,   10  ).round().astype(int)
    df["SleepHours"]        = df["SleepHours"].round(1)
    df["ScreenTime"]        = df["ScreenTime"].round(1)
    return df


def generate_dataset(n_per_class=N_PER_CLASS, save_path="data/mood_dataset.csv"):
    """
    Generate the full dataset and save to CSV.

    Returns the DataFrame.
    """
    stable   = generate_class(n_per_class, STABLE_PROFILE,   "Stable")
    moderate = generate_class(n_per_class, MODERATE_PROFILE, "Moderate Risk")
    high     = generate_class(n_per_class, HIGH_RISK_PROFILE,"High Risk")

    df = pd.concat([stable, moderate, high], ignore_index=True)
    df = add_global_noise(df)
    df = enforce_bounds(df)

    # Shuffle rows so classes aren't in order
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"[dataset] Generated {len(df)} records → {save_path}")
    print(f"[dataset] Class distribution:\n{df['EmotionalState'].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    generate_dataset()
