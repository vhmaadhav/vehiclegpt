# Three-layer result (v4 Qwen3-0.6B, Pi 5, Q4_0)

Definitions (per arm, pooled over the comparable sets):
- N: all queries.
- A: accepted answers, meaning emitted tool answers (not ABSTAIN, CLARIFY, low-margin gate or refusal).
- W: silent-wrong, meaning an accepted answer that differs from the target.
- W/N: silent-wrong over all queries. W/A: selective risk, silent-wrong over accepted answers.
- A/N: coverage, accepted over all queries.
- Exact: exact match with the target. Wilson 95% CIs are in brackets.
- McNemar: paired exact two-sided p, arm vs raw v4 (arm a), on exact match.

| arm | N | exact | W/N | W/A | A/N | McNemar vs a (p) |
|---|---|---|---|---|---|---|
| a | 376 | 261/376 = 0.694 [0.646, 0.739] | 37/376 = 0.098 [0.072, 0.133] | 37/218 = 0.170 [0.126, 0.225] | 218/376 = 0.580 [0.529, 0.629] | baseline |
| b | 376 | 261/376 = 0.694 [0.646, 0.739] | 37/376 = 0.098 [0.072, 0.133] | 37/218 = 0.170 [0.126, 0.225] | 218/376 = 0.580 [0.529, 0.629] | 1.0 |
| c | 376 | 236/376 = 0.628 [0.578, 0.675] | 30/376 = 0.080 [0.057, 0.112] | 30/186 = 0.161 [0.115, 0.221] | 186/376 = 0.495 [0.445, 0.545] | 0.0 |
| d | 376 | 229/376 = 0.609 [0.559, 0.657] | 6/376 = 0.016 [0.007, 0.034] | 6/163 = 0.037 [0.017, 0.078] | 163/376 = 0.433 [0.384, 0.484] | 0.000256 |

Per-set detail is in the JSON under arms.<arm>.by_set.
