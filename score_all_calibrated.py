#!/usr/bin/env python3
"""
score_all_calibrated.py

Scores all screenshots using a single Claude vision call per batch,
with fixed anchor sites injected into every prompt for consistent calibration.

Anchors (from human Elo labels):
  rootsculinair-nl        → 90  (excellent)
  kuysten-watersport-nl   → 88  (excellent)
  househunting-nl         → 84  (excellent)
  vean-tattoo-nl          → 80  (good/excellent border)
  nd-awake-nl             →  5  (error/offline)
  motorskills-nl          → 25  (poor)

Output: quality-scores-v2.json
"""

import anthropic
import base64
import json
import os
import time
from pathlib import Path

SCREENSHOTS_DIR = Path(".")
OUTPUT_FILE     = "quality-scores-v2.json"
BATCH_SIZE      = 20   # smaller batches = more consistent
SLEEP_BETWEEN   = 1.0  # seconds between API calls

# Fixed anchor sites for calibration
ANCHORS = [
    ("rootsculinair-nl",      90),
    ("kuysten-watersport-nl", 88),
    ("househunting-nl",       84),
    ("vean-tattoo-nl",        80),
    ("motorskills-nl",        25),
    ("nd-awake-nl",            5),
]

SYSTEM_PROMPT = """You are a professional web designer scoring website quality from hero screenshots.

Score each website 0-100 based on VISUAL quality only:
- Typography quality and hierarchy
- Color palette and consistency
- Layout and use of whitespace
- Professional imagery and graphics
- Overall polish and modernity

SCORING SCALE (use the full range):
90-100: World-class — could be an award-winning agency site
80-89:  Excellent — professional, modern, strong brand identity
70-79:  Good — clean and competent, minor issues
50-69:  Average — functional but generic, dated, or inconsistent
30-49:  Below average — poor layout, bad typography, cluttered
15-29:  Poor — very bad design, broken elements, clearly amateur
0-14:   Error/offline — blank page, error screen, broken layout

CALIBRATION — always score relative to these anchors:
- rootsculinair-nl = 90 (stunning restaurant site, rich dark theme)
- kuysten-watersport-nl = 88 (clean nautical brand, great photography)
- househunting-nl = 84 (modern real estate, strong typography)
- vean-tattoo-nl = 80 (professional tattoo studio, dark aesthetic)
- motorskills-nl = 25 (basic/dated driving school, generic layout)
- nd-awake-nl = 5 (blank/broken page, nothing visible)

Be harsh and use the full range. Most sites should score 30-70.
Only truly exceptional sites deserve 80+. Output ONLY valid JSON."""

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")

def load_anchor_images() -> list:
    """Build the anchor image content blocks."""
    blocks = []
    blocks.append({"type": "text", "text": "CALIBRATION ANCHORS (do not score these, just use as reference):\n"})
    for slug, score in ANCHORS:
        img_path = SCREENSHOTS_DIR / slug / "section-0.png"
        if img_path.exists():
            blocks.append({"type": "text", "text": f"[{slug} = {score}]"})
            blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": encode_image(str(img_path))}
            })
    blocks.append({"type": "text", "text": "\n---\nNOW SCORE THESE SITES:\n"})
    return blocks

def score_batch(client, slugs: list, anchor_blocks: list) -> dict:
    """Score a batch of slugs. Returns {slug: score}."""
    content = list(anchor_blocks)  # copy anchors

    valid_slugs = []
    for slug in slugs:
        img_path = SCREENSHOTS_DIR / slug / "section-0.png"
        if not img_path.exists():
            continue
        content.append({"type": "text", "text": f"[{slug}]"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": encode_image(str(img_path))}
        })
        valid_slugs.append(slug)

    if not valid_slugs:
        return {}

    content.append({
        "type": "text",
        "text": f'Score each of the {len(valid_slugs)} sites above. Output ONLY a JSON array:\n[{{"slug": "...", "score": N}}, ...]'
    })

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}]
    )

    text = response.content[0].text.strip()
    # Extract JSON array
    start = text.find("[")
    end   = text.rfind("]") + 1
    if start == -1:
        raise ValueError(f"No JSON array in response: {text[:200]}")

    results = json.loads(text[start:end])
    return {r["slug"]: int(r["score"]) for r in results}


def assign_tier(score: int) -> str:
    if score >= 80: return "excellent"
    if score >= 70: return "good"
    if score >= 50: return "average"
    if score >= 30: return "below-average"
    if score >= 15: return "poor"
    return "error"


def main():
    client = anthropic.Anthropic()

    # Get all slugs with screenshots
    all_slugs = sorted([
        d for d in os.listdir(SCREENSHOTS_DIR)
        if os.path.isdir(SCREENSHOTS_DIR / d)
        and (SCREENSHOTS_DIR / d / "section-0.png").exists()
        and d not in {s for s, _ in ANCHORS}  # exclude anchors from scoring
    ])

    # Load existing v2 scores to allow resume
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            existing = json.load(f)
        done = {s["slug"] for s in existing}
        scores_map = {s["slug"]: s for s in existing}
    else:
        done = set()
        scores_map = {}

    remaining = [s for s in all_slugs if s not in done]
    total = len(all_slugs)
    print(f"\n🎯 Calibrated scoring with Claude Opus")
    print(f"   Total sites:   {total}")
    print(f"   Already done:  {len(done)}")
    print(f"   Remaining:     {len(remaining)}")

    if not remaining:
        print("✅ All done already!")
        return

    # Pre-load anchor images (reused every batch)
    print("\n📎 Loading anchor images...")
    anchor_blocks = load_anchor_images()
    anchors_loaded = sum(1 for s, _ in ANCHORS if (SCREENSHOTS_DIR / s / "section-0.png").exists())
    print(f"   {anchors_loaded}/{len(ANCHORS)} anchor images loaded")

    # Process in batches
    batches = [remaining[i:i+BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
    print(f"\n🚀 Processing {len(batches)} batches of {BATCH_SIZE}...\n")

    for i, batch in enumerate(batches):
        print(f"  Batch {i+1}/{len(batches)}: {batch[0]} ... {batch[-1]}", end="", flush=True)
        try:
            results = score_batch(client, batch, anchor_blocks)
            for slug, score in results.items():
                scores_map[slug] = {"slug": slug, "score": score, "tier": assign_tier(score)}
            print(f" → {len(results)} scored ✅")

            # Save after every batch
            with open(OUTPUT_FILE, "w") as f:
                json.dump(list(scores_map.values()), f, indent=2)

        except Exception as e:
            print(f" ❌ {e}")

        if i < len(batches) - 1:
            time.sleep(SLEEP_BETWEEN)

    # Final stats
    all_scores = list(scores_map.values())
    tier_counts = {}
    for s in all_scores:
        tier_counts[s["tier"]] = tier_counts.get(s["tier"], 0) + 1

    print(f"\n{'─'*50}")
    print(f"✅ Done! {len(all_scores)} sites scored")
    print(f"   Tiers: {tier_counts}")
    print(f"   Output: {OUTPUT_FILE}")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    main()
