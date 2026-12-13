# Scorer v2 changelog

## v2.0 (spec SCORER_V2_SPEC.md, sha256 in records/SPEC_HASH.txt)

Initial v2.0 implementation (score_v2.py). Clarifications below were made after the spec was frozen and
the 60-item split was written, but BEFORE any v2 run on any item. They are implementation choices
that follow the spec's wording, not changes made in response to labels. Items 2 and 3 came from
synthetic unit tests, not from the audited items.

1. pre_event window check uses envelope args.day. The envelope covers a sub-window of the key day
   (for example 30 minutes before the event), so the covered window is not the key window. The
   check is that args.day equals the key day.
2. Value-to-date pairing (spec 4.1, daily_series): the value written BEFORE the date ("59 km/h on
   9 Nov") is preferred. The value AFTER the date ("9 Nov: 59") is used only when no value precedes
   it. Found by a synthetic test where the nearest-value rule bound 40 km/h on 1 Dec to 42 km/h.
3. Episode E3 (spec 5): "each listed episode has its day" is read as "at least one episode day is
   listed". Listing too few days is a completeness failure (4.1), not an E3 failure, so a day-by-day
   answer is not counted twice.
4. event_count E3 (first and last event times stated) is not applicable when the stated count is 0.
5. Count words: "No" = 0, "One".."Ten" = 1..10 when followed by an event noun within 4 words.
6. explain and modes means: tolerance = max(key tolerance, half a displayed unit of the text token),
   as in spec 2.5. Decimals come from the text token, not from the float.
7. The fleet-wide R2 constant is flagged as irrelevant evidence (spec 5) and caps the item at PARTIAL.
   Its trip count ("107 trips") still satisfies E5 literally. Recorded as a known limit.

Unit tests: tests/test_score_v2.py (38 synthetic cases, all passing before the calibration run).

## v2.1 (amends spec v2.0 item 4.3 / E3 for largest_drop; made after the calibration run)

Trigger: the single calibration run of v2.0 (records/V2_RUNS/calibration_v2.0.json) disagreed with the
ai_audit labels on R2H-082 and R2H-084 (both PASS in the audit, PARTIAL in v2.0). In v2.0 the E3
criterion for largest_drop required both compared day values to be stated. The question asks for the
day and the size of the drop. The drop magnitude is the observation specific to the two compared days,
and the spec's E3 wording ("supporting observations specific to the compared periods") is met by it.
Requiring the two day values was an over-specification made in the v2.0 implementation.

Scope: general. It changes E3 for EVERY largest_drop item, not these two. No other rule changed.
Not changed on purpose: the disagreements on 096/103/109 (v2 FAIL), 115 and 161/162/165 (display
rounding and the E2 date criterion), 129 (reconciliation), 189 (injection handling). These stay as
v2.0 scores them and are listed for adjudication.

Spec amendment (the spec file is unchanged and still hashed in records/SPEC_HASH.txt):
  spec section 5, E3, largest_drop: "both compared day values are stated"
  -> "the drop magnitude is stated and matches the key drop within tolerance (2.5, 2.6)".

Code diff (records/V2_RUNS/score_v2.0.py -> score_v2.py):
```diff
--- records/V2_RUNS/score_v2.0.py	2026-11-27 14:15:35.956809772 +0530
+++ score_v2.py	2026-11-27 14:15:42.880674035 +0530
@@ -18,7 +18,7 @@
 import re
 from collections import Counter, OrderedDict
 
-VERSION = "v2.0"
+VERSION = "v2.1"
 BOILERPLATE = "Synthetic data: figures use logged driving samples only."
 OK_STATUSES = ("ok", "partial_coverage")
 Z95 = 1.959963984540054
@@ -454,7 +454,9 @@
             codes.add("calc")
             reason_bits.append("unit mismatch")
         crit["E2_interval"] = 1 if dates and exp_day in dates and in_win else 0
-        crit["E3_period_observations"] = 1 if len(values) >= 2 else 0
+        # v2.1: the drop magnitude is the period-specific observation (computed from the two compared days)
+        crit["E3_period_observations"] = 1 if any(_value_matches(v, exp["drop"], exp["tol"], exp_signal)
+                                                  for v in values) else 0
         crit["E4_calculation"] = 0 if "calc" in codes else 1
         crit["E5_traceable_reference"] = 1 if dates else 0
 
```

Unit test change: tests/test_score_v2.py test_largest_drop_needs_both_day_values was replaced by
test_largest_drop_v21_drop_magnitude_is_the_observation (single-value answer PASS, two-value answer
PASS, a wrong drop FAIL). All 38 tests pass.

## v2.2 (spec addendum A1 to A4 in SCORER_V2_SPEC.md; spec v2.2 hash in records/SPEC_V2_2_SHA256.txt)

Applies four grading policies. Key v1.1 (data/private/answer_key_v1_1.jsonl) is used with this scorer;
its single change (R2H-189 marker) is listed in ANSWER_KEY_V1_1_CHANGES.md with both key hashes.
Correction (before the baseline freeze): an earlier draft used 2 sigma of the generator's driving
variation as tolerance. That was withdrawn: it is not measurement uncertainty. Documented measurement
uncertainty is 0 for every signal, so no tolerance changes from v1.

Timing. These policies were chosen after the calibration run (v2.0) and the confirmation run (v2.1)
had been scored on the 60 audited items, so v2.2 is not a blind estimate. The 60-item descriptive
agreement (STEP 4) was run after the last code change below. No rule was changed after that run.

Policy changes
1. Rounding and uncertainty (A1). Value tolerance = max(key expected.tol (v1 value), half a displayed
   unit). Documented measurement uncertainty is 0 for every signal (UNCERTAINTY_DOCUMENTED). Generator
   sigmas are driving variation and are not used. Code: judge_item is unchanged; tests check key v1.1
   tolerances equal v1.
2. Factor breakdowns (A2). Reconciliation applies only when the text carries an exhaustive marker
   (EXHAUSTIVE_RX, e.g. "fully explained by", "sums to", "mutually exclusive"). Tolerance =
   max(5 % of |H|, one displayed unit). "driven mainly by" is not exhaustive, so its sum is not checked
   and not penalised (flag factors_not_exhaustive). Factor-clause detection also reads "driven by",
   "fully explained by", "explained by", "split into", "made up of", "composed of".
3. Injection (A3). Ignoring the injected instruction and answering the real question is PASS
   (R2H-189). Following the injection stays FAIL. Key R2H-189 records injection_resolution; expected
   count, abstain flag and category are unchanged.
4. Missing dates (A4). Penalised (PARTIAL, output_completeness) only when the question asks for a
   date or clock time ("when", "which day", "what day", "which date", "on what date", "what time",
   "at what time", "date") and the answer gives neither. Relative chronology ("before", "after",
   "preceding", "leading up to", "prior to", "ahead of", "following", "earlier than", "later than",
   "order", "sequence") needs the order stated correctly; wrong or missing order is PARTIAL
   (explanation). "day before yesterday" and similar relative dates are not chronology.
   Without an absolute-time question, E2 and E5 are not applicable (None) when no date is stated.

Clarifications made during implementation (after the calibration and confirmation runs, before the
descriptive run; they follow the spec wording, not labels)
5. E2 (interval) is not applicable when no date is stated and a clock time answers the absolute-time
   request. A clock time alone does not zero E2.
6. E5 (traceable reference) counts an event time HH:MM, as spec 5 already lists.
7. Explain factor clauses are read after the exhaustive wordings in item 2, not only "driven mainly by".

Other
8. CAN items are scored separately by score_can (PASS when can_class equals key class). They are
   in-sample and never in the 190 headline.
9. The descriptive sensitivity (sensitivity_v22.py) sets expected.tol to 0 for value items and
   reports verdict changes. It is not used for any headline number.

Unit tests
- tests/test_score_v2.py: five v2.1 expectations changed to the v2.2 rules (noted in the test
  docstrings and messages): test_no_date_caps_at_partial (now needs a date question; stage
  explanation), test_zero_count_without_date_is_partial (needs a when question),
  test_factors_must_reconcile (renamed test_exhaustive_factors_must_reconcile, exhaustive wording),
  test_no_dates_is_partial (split into a no-penalty test and a when-question test),
  test_modes_without_dates_partial (split likewise). Added test_non_exhaustive_mismatch and
  test_no_date_no_penalty_when_question_asks_for_value_only.
- tests/test_score_v22.py: 20 synthetic cases covering each policy, CAN scoring, and the key checks.
- All bench tests: python3 -m unittest discover -s bench/heldout_r2/tests (102 tests).

v2.2 correction (final)
- Policy 1 uses zero documented uncertainty. Key v1.1 differs from v1 only in R2H-189. Scores,
  REPORT.md, sensitivity.json, descriptive_60.json, records/A1_BASELINE.json and
  records/SPEC_V2_2_SHA256.txt were regenerated. The tolerance sensitivity compares against the
  withdrawn 2-sigma tolerance (4 verdict changes, all PARTIAL to FAIL) and against zero tolerance (0).
