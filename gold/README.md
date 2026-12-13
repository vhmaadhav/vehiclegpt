# Gold set

The gold questions are written by humans. Agents must not write, invent, or
propose gold questions or gold answers. Agents only maintain the tooling in
this folder.

## Files

- `template.csv`: header-only CSV. Copy it and add one row per question.
- `kappa.py`: scores agreement between the two reviewers.
- `tests/test_kappa.py`: unit tests for the scorer. Its CSV fixtures are
  synthetic and are not gold data.

## Target

150 to 250 human-written questions. Each row records the author in `author_id`.

## Columns

| Column | Filled by | Meaning |
| --- | --- | --- |
| `question_id` | author | Unique ID, e.g. `Q-001`. |
| `author_id` | author | Who wrote the question. |
| `question_text` | author | The question as a user would ask it. |
| `tool_family` | author, then the agreed label after discussion | The tool family the answer should come from. |
| `expected_answer_notes` | author | Optional free text on what a correct answer contains. |
| `reviewer_1_label` | reviewer 1 | Reviewer 1's independent label. |
| `reviewer_2_label` | reviewer 2 | Reviewer 2's independent label. |
| `reviewer_notes` | either reviewer | Free text, including how a disagreement was resolved. |

## Labels

A label is either a tool family or an answer category:

- The five tool families from `bench/vehicle_tools.py`: `signal_daily_mean`,
  `largest_daily_drop`, `find_events`, `signal_before_event`, `compare_modes`.
  Use one when that family is the one that answers the question.
- `other`: the answer category for a question that no listed family can answer.

Each reviewer labels every question alone. Reviewers do not see each other's
labels or notes until both have labelled the row.

## Disagreements

When the two labels differ, the reviewers discuss the row and agree on one
label. Record the agreed label in `tool_family` and the reason in
`reviewer_notes`. Leave the two reviewer columns as they were, because kappa
is computed on the independent labels.

## Scoring

Run this once the file is fully labelled:

```
python3 gold/kappa.py path/to/labelled.csv
```

The script prints the rows used, observed and expected agreement, per-label
counts for each reviewer, and `kappa` to three decimals. It exits nonzero if:

- any row is missing a reviewer label,
- any label is not a valid label (use `--labels` to pass a different list), or
- there are fewer than 150 labelled rows. Pass `--allow-small` to score a
  smaller file anyway; the output then carries a warning.

Run the tests with `pytest -q gold/tests`.
