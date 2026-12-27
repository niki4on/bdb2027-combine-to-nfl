# Does Combine movement tracking add anything to the stopwatch for pass rushers?

**Short answer.** Combine tracking agrees with the official stopwatch (r = 0.935 for the 40), but it does not predict NFL performance better than the stopwatch, size and draft slot already do. I tested this for 103 pass rushers and for 112 receivers, in 17 checks and 3 hold-out splits. The result is a null result, and I report it with its uncertainty.

## The football question

A pass rusher wins or loses the snap in the first second. Scouts watch the 40-yard dash, the 10-yard split, the vertical and the broad jump as proxies for that first step. The new Combine tracking data (x, y, speed, acceleration at 10 Hz) shows how a player moves, not only how long it took. The question for this submission: **does that extra detail help predict how quickly a rookie pass rusher gets off the ball in real NFL games?**

## Data and link between Combine and NFL

- **Combine side:** `combine_results.csv` (stopwatch times, jumps, height, weight, arm length), `combine_tracking.csv` (463,189 rows, 40-yard dash and position drills), `players.csv` (position, draft pick).
- **NFL side:** `player_play.csv`. For every pass-rush snap it has `player_get_off` (seconds, lower is faster) and `time_to_pressure`. I average `player_get_off` over a player's snaps, and I define the pressure rate as the share of rush snaps with a recorded `time_to_pressure`.
- **Link:** the same `nfl_id` in both. Rookies from the 2023, 2024 and 2025 Combines, matched to their rookie-season games.
- **Who is in the sample:** DE, DT, NT and OLB with at least 50 recorded pass-rush snaps. This gives 103 players (median 263 snaps).

## Step 1: build and check features from the tracking

For each drill attempt I take the start as the first frame above 1 yard/second. From there I compute speed at 1 and 2 seconds, peak speed, distance covered at 2 seconds, and (for the dash) the time to 5, 10, 20, 30 and 40 yards using the straight-line distance from the start point. For each player and drill I keep the attempt with the highest peak speed (the fastest time for the dash).

A first version of this code was wrong. It summed the per-frame distance column, which never reached 40 yards, and produced a 40 time for only 11 of 418 players. I replaced it with the straight-line distance and checked it against the official numbers:

| Check | Result |
|---|---|
| Players with a tracked 40-yard time | 355 |
| Tracked 40 time vs official 40 time | correlation 0.935, tracking about 0.21 s slower on average |
| Tracked 10-yard time vs official 10-yard split | correlation 0.606, tracking about 0.26 s slower |

The 0.2 s gap is expected: the official clock starts at the signal, mine at the first real movement.

## Step 2: how reliable is the outcome?

I split each player's games into odd and even game ids and correlated the two halves, with the Spearman-Brown correction. Get-off is stable: **0.87**. Pressure rate is not: **0.36**. So get-off is a good target, and pressure rate is mostly noise at this sample size. I report both, but I trust the get-off result more.

## Step 3: does tracking add information?

Two ridge-regression models, each scored by 5-fold cross-validation repeated 10 times (out-of-fold R²). The outcome is standardised, so R² is the share of variance explained.

- **Stopwatch + size + draft:** 40 time, 10-yard split, vertical, broad jump, 3-cone, shuttle, weight, height, arm length, draft pick, position.
- **Stopwatch + size + draft + tracking:** the same plus the tracking features (dash and drills).

| Outcome | Stopwatch + size + draft | With tracking | Gain from tracking (95% interval) |
|---|---|---|---|
| Get-off time | 0.478 | 0.471 | -0.006 [-0.066, 0.052] |
| Pressure rate | 0.226 | 0.253 | +0.027 [-0.034, 0.096] |

The interval is a bootstrap over players (300 resamples). Both intervals include zero. **Adding the tracking features to the stopwatch model changes nothing I can distinguish from noise.**

## Step 4: which single numbers matter?

Position matters a lot (a 300-pound tackle and a 250-pound edge differ in everything), so I remove the position mean from both the feature and the outcome and then compute a rank correlation. Strongest results among 14 listed in the notebook, with bootstrap 95% intervals (the notebook shows all 14; the other five are weaker, and four of them have intervals that reach zero):

| Feature | Rank correlation with get-off | 95% interval |
|---|---|---|
| Combine weight | +0.53 | [0.39, 0.64] |
| 10-yard split (official) | +0.39 | [0.17, 0.56] |
| Broad jump | -0.37 | [-0.53, -0.17] |
| 40 time (official) | +0.36 | [0.15, 0.54] |
| Run-the-hoop drill, distance at 2 s | -0.30 | [-0.45, -0.13] |
| Run-the-hoop drill, speed at 2 s | -0.28 | [-0.47, -0.07] |
| Four-bag agility, speed at 2 s | -0.25 | [-0.41, -0.09] |
| Body-control drill, distance at 2 s | -0.24 | [-0.41, -0.03] |
| Vertical | -0.22 | [-0.42, -0.00] |

Within a position, heavier players get off slower, and faster or more explosive players get off faster. This matches what a scout expects.

## Step 5: would it help a scout?

I rank players by their out-of-fold predicted get-off, split them into four groups, and compare the actual get-off of the predicted-slowest group with the predicted-fastest group.

| Model | Actual gap, slowest minus fastest group (s) | 95% interval |
|---|---|---|
| Stopwatch + size + draft | 0.166 | [0.131, 0.205] |
| Stopwatch + size + draft + tracking | 0.159 | [0.118, 0.198] |

Both models separate fast from slow rushers by about 0.16 s. Adding tracking does not make the separation larger.

## Extra analysis added after the first result

Steps 1 to 5 are my first result. After seeing it I added more checks, so read them as robustness checks, not as a second independent test. Order of work, so nothing is hidden: (1) the first result above; (2) the same method under 7 sample definitions and 2 outcomes; (3) an adjustment of the outcome for play context; (4) receivers; (5) a hold-out by draft class. In step 5 I ran the 2025 split first and saw it, then added 2024 and 2023 so that no single split decides. I did not change the model or the features after seeing any result. Every variant I ran is in Figure 1 and in the notebook.

![Figure 1](docs/fig_gains.png)

**Figure 1.** Gain in out-of-fold R² from adding tracking, for all 17 checks. 14 intervals include zero. The 3 that exclude zero are all negative.

**Play context.** A rusher's average get-off depends on the situation: down, distance, formation, coverage, blitzing. I fitted a ridge model of get-off on this context (R² 0.20, cross-validated by player) and used the residual as the outcome. Split-half reliability falls from 0.87 to 0.64, and the stopwatch model explains almost nothing of it (R² 0.059). Tracking again adds nothing: -0.045 [-0.084, -0.002]. So most of what the stopwatch predicts for raw get-off is position and size, not a quality of the rusher.

**Receivers.** For WR and TE I took `separation_at_pass_forward` on route snaps (46,656 snaps, 143 players) and adjusted it for route, coverage, cushion and formation. Route-drill features from the tracking were turn angle, break speed and speed regained after the break. Adjusted separation has reliability 0.52. Result for players with 50+ route snaps:

| Group | Players | R² stopwatch + size + draft | R² with tracking | Gain (95% interval) |
|---|---|---|---|---|
| WR and TE | 112 | 0.053 | 0.019 | -0.035 [-0.062, -0.006] |
| WR only | 80 | 0.067 | 0.010 | -0.058 [-0.095, -0.011] |

Bigger receivers get less separation (rank correlation with weight -0.36, with height -0.32). Tracking features have rank correlations of at most 0.16 in size (peak vertical-route speed), and 0.10 for break exit speed.

**Hold-out by draft class.** Train on two rookie classes, test on the third.

| Test class | Pass rushers (n test) | R² stopwatch model | R² with tracking | Gain (95% interval) | Receivers gain |
|---|---|---|---|---|---|
| 2023 | 34 | 0.460 | 0.312 | -0.147 [-0.287, -0.031] | -0.035 |
| 2024 | 33 | 0.429 | 0.290 | -0.139 [-0.337, -0.008] | -0.018 |
| 2025 | 36 | 0.366 | 0.488 | +0.122 [0.017, 0.279] | -0.020 |

The 2025 pass-rusher split is the only result in this submission where tracking helps with an interval above zero. Two other classes give the opposite sign with intervals below zero, and the cross-validation over all 103 players gives -0.006. I read this as instability from about 35 test players per split, not as a finding. Tracking does not help receivers in any class.

![Figure 2](docs/fig_main.png)

**Figure 2.** Left: single features for pass-rusher get-off (position removed). Right: the hold-out gains.

**Pressure rate** is the second outcome in Figure 1. Its reliability is below 0.4 in five of seven definitions (0.36 in the main sample), so I do not trust it as a target.

Everything in this text is produced by one notebook run (version 8 of the public notebook), which prints these tables and a SHA-256 of its results file.

## What this means for a team

1. **Weight and the official numbers already carry most of the usable signal for get-off.** A scout who knows position, weight and 10-yard split knows most of what tracking can tell. Do not pay for more drill tracking to rank pass rushers.
2. **Do not use Combine tracking to rank receivers' separation.** Size explains the little that is predictable, and tracking route features add nothing in any class.
3. **Tracking is useful as a check.** A tracked 40 matches the stopwatch (0.935), so it can flag a mistimed or unusual run.
4. **Raw get-off mostly reflects position and role.** After adjusting for play context its reliability falls to 0.64, and a model of that adjusted number is weak. A team should compare rushers against context, not against raw averages.
5. **Pressure rate is too noisy** (0.36 split-half) to build a model on at this sample size.

## Limitations

- **Small sample.** 103 pass rushers, 112 receivers, about 35 per hold-out split. The intervals are wide, and a small real gain from tracking could be hiding inside them. The result is "no evidence of a gain", not "proof of no gain".
- **Rookie season only.** Players are matched to their first NFL games. Team scheme, role and opponents are not controlled.
- **Outcome definition.** I use the `player_get_off` column as supplied. I did not check how it was measured, and the sample only has snaps where it was recorded.
- **Drill features.** Not every player ran every drill. I only keep features available for at least 70% of the sample and fill gaps with the median inside each cross-validation fold.
- **Choices made after seeing a result.** Listed in "Extra analysis". The 2025 class was seen before 2023 and 2024.
- **No causal claim.** These are associations in a small group of rookies.

## Reproducibility

All numbers come from the public notebook (https://www.kaggle.com/code/mykytaalkhanov/combine-tracking-vs-pass-rush-get-off), which runs end to end on the competition data in about a minute. The code and this text are in the repository https://github.com/niki4on/bdb2027-combine-to-nfl. The notebook prints a SHA-256 of its results file so the numbers in this text can be checked against a run.
