# Does Combine movement tracking add anything to the stopwatch for pass rushers?

**Short answer.** For edge and interior rushers, the Combine tracking data lines up well with the official stopwatch, but it does not predict NFL get-off any better than the stopwatch, size and draft slot already do. I tested this on 103 pass rushers with a method that reports its own uncertainty, and the honest result is a null result.

## The football question

A pass rusher wins or loses the snap in the first second. Scouts watch the 40-yard dash, the 10-yard split, the vertical and the broad jump as proxies for that first step. The new Combine tracking data (x, y, speed, acceleration at 10 Hz) shows how a player moves, not only how long it took. The question for this submission: **does that extra detail help predict how quickly a rookie pass rusher gets off the ball in real NFL games?**

If it did, a team could scout the first 2 seconds of a drill and not only the finish time. If it did not, we learn that the existing numbers already capture the signal, and teams can stop looking for it in the tracking.

## Data and link between Combine and NFL

- **Combine side:** `combine_results.csv` (stopwatch times, jumps, height, weight, arm length), `combine_tracking.csv` (463,189 rows, 40-yard dash and position drills), `players.csv` (position, draft pick).
- **NFL side:** `player_play.csv`. For every pass-rush snap it has `player_get_off` (seconds, lower is faster) and `time_to_pressure`. I average `player_get_off` over a player's snaps, and I define the pressure rate as the share of rush snaps with a recorded `time_to_pressure`.
- **Link:** the same `nfl_id` in both. Rookies from the 2023, 2024 and 2025 Combines, matched to their rookie-season games.
- **Who is in the sample:** DE, DT, NT and OLB with at least 50 recorded pass-rush snaps. This gives 103 players (median 263 snaps). The sample is small because only part of the 510 rookies rush the passer often enough.

## Step 1: build and check features from the tracking

For each drill attempt I take the start as the first frame above 1 yard/second. From there I compute speed at 1 and 2 seconds, peak speed, distance covered at 2 seconds, and (for the dash) the time to 5, 10, 20, 30 and 40 yards using the straight-line distance from the start point. For each player and drill I keep the attempt with the highest peak speed (the fastest time for the dash).

A first version of this code was wrong. It summed the per-frame distance column, which never reached 40 yards, and produced a 40 time for only 11 of 418 players. I replaced it with the straight-line distance and checked it against the official numbers:

| Check | Result |
|---|---|
| Players with a tracked 40-yard time | 355 |
| Tracked 40 time vs official 40 time | correlation 0.935, tracking about 0.21 s slower on average |
| Tracked 10-yard time vs official 10-yard split | correlation 0.606, tracking about 0.26 s slower |

The 0.2 s gap is expected: the official time starts at the start signal, my start is the first frame with real movement. The 10-yard time is noisier, because a small error at the start is a large share of a short time.

## Step 2: how reliable is the outcome?

I split each player's games into odd and even game ids and correlated the two halves, with the Spearman-Brown correction. Get-off is stable: **0.87**. Pressure rate is not: **0.36**. So get-off is a good target, and pressure rate is mostly noise at this sample size. I report both, but I trust the get-off result more.

## Step 3: does tracking add information?

Three ridge-regression models, each scored by 5-fold cross-validation repeated 20 times (out-of-fold R²). The outcome is standardised, so R² is the share of variance explained.

- **Stopwatch + size + draft:** 40 time, 10-yard split, vertical, broad jump, 3-cone, shuttle, weight, height, arm length, draft pick, position.
- **Tracking only:** the tracking features (dash and drills) and position.
- **Both.**

| Outcome | Stopwatch + size + draft | Tracking only | Both | Gain from tracking (95% interval) |
|---|---|---|---|---|
| Get-off time | 0.477 | 0.380 | 0.472 | -0.005 [-0.062, 0.059] |
| Pressure rate | 0.221 | 0.180 | 0.250 | +0.030 [-0.029, 0.097] |

The interval is a bootstrap over players (500 resamples). Both intervals include zero. **The tracking features alone explain about 38% of the variance in get-off, which is real signal, but adding them to the stopwatch model changes nothing I can distinguish from noise.**

![Summary figure](fig_summary.png)

*Left: cross-validated R² of the three models. Middle: the strongest single features with bootstrap intervals. Right: actual get-off gap between the groups a model ranks slowest and fastest. Scatter plots of tracked vs official 40 time and of 40 time vs get-off are in Version 1 of the notebook.*

## Step 4: which single numbers matter?

Position matters a lot (a 300-pound tackle and a 250-pound edge differ in everything), so I remove the position mean from both the feature and the outcome and then compute a rank correlation. Strongest results, with bootstrap 95% intervals:

| Feature | Rank correlation with get-off | 95% interval |
|---|---|---|
| Combine weight | +0.53 | [0.38, 0.66] |
| 10-yard split (official) | +0.39 | [0.19, 0.57] |
| Broad jump | -0.37 | [-0.54, -0.13] |
| 40 time (official) | +0.36 | [0.13, 0.54] |
| Vertical | -0.22 | [-0.42, -0.02] |
| Run-the-hoop drill, distance at 2 s | -0.30 | [-0.47, -0.13] |
| Four-bag agility, speed at 2 s | -0.25 | [-0.40, -0.09] |

Within a position, heavier players get off slower, and faster or more explosive players get off faster. This matches what a scout expects. The two best tracking features come from drills where the player moves in a pattern, and they are real but weaker than weight and the official 10-yard split.

## Step 5: would it help a scout?

I rank players by their out-of-fold predicted get-off, split them into four groups, and compare the actual get-off of the predicted-slowest group with the predicted-fastest group.

| Model | Actual gap, slowest minus fastest group (s) | 95% interval |
|---|---|---|
| Stopwatch + size + draft | 0.166 | [0.128, 0.203] |
| Stopwatch + size + draft + tracking | 0.159 | [0.118, 0.197] |

Both models separate fast from slow rushers by about 0.16 s, which is large next to a typical spread of 0.1 s (standard deviation). Adding tracking does not make the separation larger.

## Extra analysis added after the first result

The first result (Steps 1 to 5) used one definition of the sample: DE, DT, NT and OLB with at least 50 snaps. After I had that result, I added a wider set of checks to see whether the null result depends on that choice. I ran the same method under seven definitions and show **all of them**, including the ones that do not point in the same direction. This was added after seeing the first result, so treat it as a robustness check and not as a second independent test. The main row is rerun with 10 cross-validation repeats and 300 bootstrap resamples (the first run used 20 and 500), so its numbers differ slightly from Step 3.

Get-off time (lower is faster):

| Definition | Players | Split-half reliability | R² stopwatch + size + draft | R² with tracking | Gain | 95% interval |
|---|---|---|---|---|---|---|
| Main: DE/DT/NT/OLB, 50+ snaps | 103 | 0.87 | 0.478 | 0.471 | -0.006 | [-0.066, 0.052] |
| DE/DT/NT/OLB, 25+ snaps | 114 | 0.85 | 0.479 | 0.482 | +0.003 | [-0.047, 0.045] |
| DE/DT/NT/OLB, 100+ snaps | 85 | 0.91 | 0.475 | 0.495 | +0.020 | [-0.047, 0.090] |
| Edge only (DE/OLB), 50+ snaps | 57 | 0.80 | 0.232 | 0.280 | +0.049 | [-0.100, 0.206] |
| Interior only (DT/NT), 25+ snaps | 51 | 0.72 | 0.195 | 0.169 | -0.026 | [-0.121, 0.088] |
| All positions with get-off data, 50+ snaps | 105 | 0.87 | 0.435 | 0.399 | -0.036 | [-0.096, 0.032] |
| All positions with get-off data, 25+ snaps | 118 | 0.85 | 0.463 | 0.443 | -0.020 | [-0.087, 0.046] |

Pressure rate:

| Definition | Players | Split-half reliability | R² stopwatch + size + draft | R² with tracking | Gain | 95% interval |
|---|---|---|---|---|---|---|
| Main: DE/DT/NT/OLB, 50+ snaps | 103 | 0.36 | 0.226 | 0.253 | +0.027 | [-0.034, 0.096] |
| DE/DT/NT/OLB, 25+ snaps | 114 | 0.37 | 0.149 | 0.140 | -0.009 | [-0.052, 0.038] |
| DE/DT/NT/OLB, 100+ snaps | 85 | 0.73 | 0.268 | 0.273 | +0.005 | [-0.069, 0.082] |
| Edge only (DE/OLB), 50+ snaps | 57 | 0.17 | 0.114 | 0.101 | -0.012 | [-0.123, 0.115] |
| Interior only (DT/NT), 25+ snaps | 51 | 0.46 | -0.085 | -0.103 | -0.018 | [-0.103, 0.036] |
| All positions with get-off data, 50+ snaps | 105 | 0.30 | 0.260 | 0.274 | +0.014 | [-0.050, 0.089] |
| All positions with get-off data, 25+ snaps | 118 | 0.35 | 0.269 | 0.236 | -0.033 | [-0.079, 0.020] |

What the 14 rows say: every interval includes zero. The gain from tracking is positive in 6 rows and negative in 8, and it moves with sample size and definition, which is what noise looks like. The largest gain (edge rushers, get-off, +0.049) comes from the smallest sample (57 players) and has the widest interval. The edge-only and interior-only groups have lower stopwatch R² and lower reliability, so I would not read anything into them. The conclusion does not change: no evidence that tracking adds to the stopwatch. The result for pressure rate stays unreliable, since its reliability is below 0.4 in five of seven definitions.

The extra checks are in Version 2 of the notebook (the checks are printed there with a SHA-256 of the saved results file). Steps 4 and 5 and the scatter plots come from Version 1 and use the main definition only.

## What this means for a team

1. **Weight and the official numbers already carry most of the usable signal for get-off.** A scout who knows a player's position, weight and 10-yard split knows most of what the tracking can tell them.
2. **Tracking can still be used as a check.** The tracked 40 matches the stopwatch (0.935), so tracking can validate a time that looks odd, or provide a time where the stopwatch is missing.
3. **Do not expect a pressure model from this.** The pressure rate is not reliable enough (0.36 split-half) at this sample size.

## Limitations

- **Small sample.** 103 players. The intervals are wide, and a small real gain from tracking could be hiding inside them. The result is "no evidence of a gain", not "proof of no gain".
- **Rookie season only.** Players are matched to their first NFL games. Team scheme, role and opponents are not controlled.
- **Outcome definition.** I use the `player_get_off` column as supplied. I did not check how it was measured, and the sample only has snaps where it was recorded.
- **Selection.** Players need 50 recorded pass-rush snaps, so players who rushed rarely are left out.
- **Drill features.** Not every player ran every drill. I only keep features available for at least 70% of the sample and fill gaps with the median inside each cross-validation fold.
- **No causal claim.** These are associations in a small group of rookies.
- **Football depth.** I did not use film or scheme information. A coach would add context (alignment, stunts, double teams) that this analysis cannot see.

## Reproducibility

All numbers come from the public notebook, which runs end to end on the competition data in about a minute. Version 1 is the first analysis (Steps 1 to 5). Version 2 adds the extra checks. The code and this text are in the repository https://github.com/niki4on/bdb2027-combine-to-nfl. The notebook prints a SHA-256 of its results file so the numbers in this text can be checked against a run.

## Next steps

With more seasons, the same method could be rerun on more players, which would narrow the intervals. A model that uses the whole speed curve instead of a few summary numbers is the natural next test, but it needs more players than 103 to be worth trying.
