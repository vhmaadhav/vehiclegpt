# VehicleGPT R2 held-out product benchmark (R2-H)

Tests the product as it is on telemetry and questions it has never used.

## Protocol
1. **Freeze.** `python3 bench/heldout_r2/verify_freeze.py --write` once. It writes MANIFEST.json
   (SHA-256 of questions, answer key, telemetry, rubric and the 50-item split; product commit
   2aa00e8; prompt and routing file hashes; UTC time). Run `verify_freeze.py` with no flag before
   every evaluation: it fails if any file or product prompt file has changed.
2. **Evaluate.** `build_store.py` makes the store. Copy it to the Pi and run `run_on_pi.py` inside the
   launcher in its docstring, once per model build. Then `score.py --results <file>`.
3. **Human check.** `make_rating_sheets.py --results <file>` writes identical blinded sheets for
   rater_A and rater_B (50 items, stratified). Raters work alone and fill rubric.json criteria.
   `kappa.py` gives rater kappa, AI-to-human agreement and the adjudicated score.
4. **Never tune on this set.** No prompt, route, rule or threshold changes are made against R2-H.
   A fix needs a new set (new seed, new templates) and a note in the run log.
5. **No hand-written items.** Agents maintain the scripts only; questions come from questions.py.

## Files
- `gen_telemetry.py`: fleet, seed 7301, 2026-11-01 to 2026-12-12 (42 days), 4288 samples, 36 events.
- `oracle.py`: expected answers from the raw CSVs only. It imports no product code.
- `questions.py`: 200 questions (80/40/30/20/20/10) and the answer key; applies the overlap gate.
- `overlap.py`: exact, normalised and TF-IDF cosine against Gold-200, stress-100, the why set and router text.
- `rubric.json`: automatic judging rules and the five human criteria with decision rules.
- `score.py`, `kappa.py`, `make_rating_sheets.py`, `run_on_pi.py`, `verify_freeze.py`, `build_store.py`.
- `tests/`: `python3 -m unittest discover -s bench/heldout_r2/tests`.
- `data/private/`: answer key and store (git-ignored). Do not give these to the product or raters.

## Known limits
- The product accepts only three vehicle slots and fixed dates. The fleet is loaded into the
  `synthetic` slot of a separate store, and every question carries reference_time 2026-12-13T09:00Z.
- The 10 CAN items run the product's built-in replay sessions, so they are not unseen telemetry.
  Their expected classes come from the session names, not an independent derivation.
- The product's trip segmentation may differ from the oracle's (explain_change has a 3 % tolerance).
- The derived-analytics code builds the store, so it is shared plumbing, not independent.
