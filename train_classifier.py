#!/usr/bin/env python3
"""
train_classifier.py

Trains a website quality classifier using CLIP embeddings + GradientBoosting.
Input:  quality-scores.json + screenshots/<slug>/section-0.png
Output: website_quality_model.pkl  (model + scaler, ready for inference)

Usage:
  python3 train_classifier.py
"""

import json
import os
import pickle
import numpy as np
from PIL import Image

import torch
import clip
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# ── Config ──────────────────────────────────────────────────────────────────
SCORES_FILE  = "quality-scores.json"
SCREENSHOTS  = "."          # root of screenshots folder
MODEL_OUTPUT = "website_quality_model.pkl"
DEVICE       = "mps" if torch.backends.mps.is_available() else "cpu"

# ── Load CLIP ────────────────────────────────────────────────────────────────
print(f"\n🔧 Loading CLIP ViT-B/32 on {DEVICE}...")
model, preprocess = clip.load("ViT-B/32", device=DEVICE)
model.eval()

# ── Load scores ──────────────────────────────────────────────────────────────
with open(SCORES_FILE) as f:
    scores = json.load(f)

# Filter out error/offline sites (score < 10) — they add noise
valid = [s for s in scores if s["score"] >= 10]
print(f"📊 {len(scores)} total scores → {len(valid)} usable (score ≥ 10)")

# ── Extract embeddings ───────────────────────────────────────────────────────
print(f"\n🖼  Extracting CLIP embeddings...")
embeddings = []
labels     = []
slugs_used = []
skipped    = 0

for i, entry in enumerate(valid):
    slug = entry["slug"]
    img_path = os.path.join(SCREENSHOTS, slug, "section-0.png")

    if not os.path.exists(img_path):
        skipped += 1
        continue

    try:
        img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = model.encode_image(img).cpu().numpy().flatten()
        embeddings.append(emb)
        labels.append(entry["score"])
        slugs_used.append(slug)

        if (i + 1) % 100 == 0:
            print(f"   {i+1}/{len(valid)} processed...")
    except Exception as e:
        skipped += 1
        print(f"   ⚠️  Skipped {slug}: {e}")

X = np.array(embeddings)
y = np.array(labels)
print(f"\n✅ Embedded {len(X)} sites ({skipped} skipped)")
print(f"   Feature shape: {X.shape}")
print(f"   Score range:   {y.min():.0f} – {y.max():.0f}, mean {y.mean():.1f}")

# ── Train ────────────────────────────────────────────────────────────────────
print(f"\n🏋️  Training GradientBoosting regressor...")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("gbr",    GradientBoostingRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    ))
])

# 5-fold cross-validation
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
print(f"   CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

mae_scores = -cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
print(f"   CV MAE: {mae_scores.mean():.1f} ± {mae_scores.std():.1f} points")

# Fit on all data
pipeline.fit(X, y)

# ── Save ─────────────────────────────────────────────────────────────────────
payload = {
    "pipeline":   pipeline,
    "clip_model": "ViT-B/32",
    "slugs":      slugs_used,
    "n_samples":  len(X),
    "cv_r2_mean": cv_scores.mean(),
    "cv_mae_mean": mae_scores.mean(),
}
with open(MODEL_OUTPUT, "wb") as f:
    pickle.dump(payload, f)

print(f"\n💾 Model saved → {MODEL_OUTPUT}")
print(f"\n{'─'*50}")
print(f"  Sites trained on: {len(X)}")
print(f"  CV R²:            {cv_scores.mean():.3f}  (1.0 = perfect)")
print(f"  CV MAE:           {mae_scores.mean():.1f} points")
print(f"  Model file:       {MODEL_OUTPUT}")
print(f"{'─'*50}\n")
print("✅ Done! Run infer.py to score new screenshots.")
