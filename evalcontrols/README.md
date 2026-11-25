# evalcontrols

Controls for personalised evaluation of wearable workload and stress models.

In most laboratory studies each condition is recorded as one contiguous block. A personal model trained and tested on
windows of the same recording can then separate the conditions by recognising the block, or the time of recording,
instead of the user's state. `evalcontrols` runs the usual evaluation protocols side by side with five controls that
show how much of a reported accuracy could come from block identity and time.

## Input

One row per feature window:

| column | meaning |
|---|---|
| `person` | participant identifier |
| `session` | recording session of that person |
| `block` | identifier of one contiguous block of a single condition |
| `condition` | condition of the block, e.g. `rest`, `easy`, `hard` |
| `t_start`, `t_end` | window start and end in seconds from the start of the session |
| features | numeric columns |

## Protocols (binary contrast, condition `a` = 0, `b` = 1)

| function | trains on | tests on |
|---|---|---|
| `random_windows` | random half of the person's windows | the other half |
| `same_session` | first `k` windows of each condition block | later windows of the same blocks (optional gap) |
| `later_block` | same training windows | later blocks of the same conditions in the same session |
| `cross_session` | same training windows | the same conditions in another session |
| `leave_one_person_out` | all other people | the person's test windows of `same_session`, or (`test='another_session'`) the windows of `cross_session` |

## Controls

| control | question | expected without leakage |
|---|---|---|
| `constant_block_test` | Can the protocol separate the first and second half of one block with no load difference? | 0.5 |
| `shared_direction_test` | Does the within-block change have a direction shared across people? (sign-flip permutation) | 0.5, p > 0.05 |
| `repeated_condition_test` | Can the protocol separate two blocks of the same condition? | 0.5 |
| `time_only` | How well does time since session start alone score under this protocol? | well below the physiological model |
| `gap_filter` / `without_slow_signals` | Does accuracy survive a training–test gap and the removal of slowly varying signals (EDA level, skin temperature)? | little change |

`audit_report(df, features, a, b, rest='rest', repeated=...)` runs all of them and returns one table with the mean
per-person AUROC, a 95% person-level bootstrap interval and the number of people.

```python
import evalcontrols as ec
d = ec.rest_normalise(windows, features, rest='rest')
print(ec.audit_report(d, features, 'easy', 'hard', rest='rest', repeated='easy'))
```

## Checks

`test_evalcontrols.py` simulates recordings with known properties (white noise, a drift shared across people,
person-specific trends, a real load effect, reversed condition order) and checks that each function behaves as
expected (`python -m pytest test_evalcontrols.py`). `examples/universe_audit.py` reproduces the UNIVERSE values
reported in the paper from the derived window table (random windows 0.99, same session with a 60 s gap 0.88, another
session 0.45, constant-block test 0.75 with a 60 s gap).

Requirements: numpy, pandas, scipy, scikit-learn (pytest for the checks).
