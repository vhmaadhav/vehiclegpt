# OOD set v1: synthetic, from a different model family (frozen 2026-12-02)

- **File:** `ood_v1.jsonl`, 60 items, sha256 `6ef7c0bae6c3cdab702ccb8be1ae18cf9b923dd9222e08aa629ff26f16a6799d`
- **Author:** Claude (Anthropic). It wasn't the Qwen teacher, and nothing came from the template bank. Generator: `make_ood_v1.py`.
- **Deck wording:** "synthetic out-of-distribution set written by a different model family, frozen before scoring". Never "human-written".
- **Six slices of 10:** owner_casual, technician, hinglish, asr_noise, date_formats, distractor. All 12 tools appear.
- **Schema:** the same as `bench/robust_r2/robust_variants.jsonl` (`id, vtype, family, question, gold_tool, gold_args`).
- **Gold rules:**
  - `gold_args` holds only what the question pins down. Unstated defaults are not scored.
  - Dates resolve against reference 2026-10-21 12:00 UTC, using the system's own conventions for "yesterday", "last week" and "last N days".
  - End dates are inclusive.
- **Leakage check** against train, dev, robust and robust_variants (5,088 questions):
  - One near-duplicate (0.79 similarity) was replaced before freezing. The highest similarity left is 0.59.
  - 3 items share a single 6-gram with the pool, all generic phrases.

## Rules for running it
1. Copy it into the repo as `bench/ood_r2/ood_v1.jsonl` and **check the sha256 first**. Don't edit, add or drop items after this point. Any change makes it v2, with a new hash and the reason recorded.
2. Add `--items <path>` to `bench/eval_fast_call_accuracy.py`, using all items, not stratified sampling. Run unaided and guarded on the Pi, same settings as the n=60 robust run.
3. Report per slice: tool_exact, call_exact, the refusal rate, model_chosen and guard_override. Tool choice and date parsing are separate failure modes, so report them separately.
4. Choose any guard or threshold settings on the **dev split only**, never on this file.

## Found while validating the set (before any model ran)

These came from running the normaliser on the questions at commit 6750a91/5a6110b, not from scoring a model. Fix them **generically** before the OOD run. The set was not changed to accommodate them.

- **43 of 60 questions are refused** because the normaliser won't read a month-name date without a year: "Oct 5", "October 15", "21 October", "Oct 1st", "13-17 October". The refusal reads "Please write them as YYYY-MM-DD". Drivers never speak ISO dates, so a judge typing "what happened on 21 October" hits this immediately.
  - **Fix:** when no year is given, use the reference (store) year. If that lands after the reference day, use the previous year.
  - Also parse ordinals ("1st", "the 8th", "October the 8th") and day ranges ("13-17 October", "5 to 12 Oct").
- **Two dates silently go wrong. This is worse than a refusal.**
  - "between the 3rd and the 9th of October 2026" reads only the 9th, so the window is wrong with no warning.
  - "October the 8th and October the 14th" reads no dates and falls back to the default window, also with no warning.
  - **Fix:** if the question has date-like words that weren't all parsed, refuse or ask. Never fall back to a default window.
- **Add a unit test per failing format.** Use new example dates, not the OOD items themselves.
