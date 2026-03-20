# Aesthetic Index

We scraped 1,006 local business websites, scored every single one using Claude Vision, and built a rankings UI to show the results.

## What it does

1. **Scrapes** local business websites using Playwright (headless browser, screenshots every 800px)
2. **Scores** each site 0–100 using Claude Vision as the judge — evaluating layout, typography, color, hierarchy, and overall professionalism
3. **Ranks** everything in a dark UI with filtering, search, and a score histogram

## Results

- **1,006 sites** scored
- **5 excellent** (80+)
- **41 good** (70–79)
- **411 average** (50–69)
- **307 below average** (30–49)
- **47 poor** (15–29)
- **195 error/unloadable** (<15)

Top sites: rootsculinair.nl (90), kuysten-watersport.nl (88), househunting.nl (84)

## Files

| File | Description |
|------|-------------|
| `rankings.html` | Rankings UI — open locally with `quality-scores.json` in the same folder |
| `quality-scores.json` | All 1,006 scored sites with slug, score, and tier |
| `score_all_calibrated.py` | Claude Vision scoring pipeline with calibration anchors |
| `train_classifier.py` | CLIP + sklearn classifier trained on the scored sites |

## Run the rankings UI

```bash
# Just open rankings.html in a browser — it fetches quality-scores.json locally
# You'll need a local server (fetch() doesn't work from file://)
python3 -m http.server 8000
# then open http://localhost:8000/rankings.html
```

## Score new sites

```bash
pip install anthropic pillow
export ANTHROPIC_API_KEY=your_key
python3 score_all_calibrated.py
```

## Calibration anchors

The scorer is calibrated against these reference sites so scores stay consistent across batches:

| Site | Score | Why |
|------|-------|-----|
| rootsculinair.nl | 90 | Excellent — strong typography, clear hierarchy |
| kuysten-watersport.nl | 88 | Great visuals, professional layout |
| househunting.nl | 84 | Clean, modern, good UX |
| vean-tattoo.nl | 80 | Good design, clear brand |
| motorskills.nl | 25 | Poor — cluttered, dated |
| nd-awake.nl | 5 | Broken/unloadable |
