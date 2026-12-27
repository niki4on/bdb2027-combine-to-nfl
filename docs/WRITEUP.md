# Who plays faster than the stopwatch said? Combine top speed against NFL game speed

**Short answer.** A rookie reaches about 87% of his Combine top speed in NFL games if he is a receiver or defensive back, about 76% on the defensive line and about 71% on the offensive line. Within a position, the players who play faster than their Combine numbers predict are the same players in odd and even weeks (reliability 0.85) and in different seasons (rank correlation 0.42 to 0.63). So "plays faster than he tested" is a stable property of a player, not noise. Part of the stability is role: after each play is adjusted for what it asked of the player, reliability falls from 0.85 to 0.77 and stays 0.67 to 0.71 inside WR and DB. I found no reliable link between the residual and the next season's receiver separation or coverage result.

## The football question

A scout reads a Combine speed number as a ceiling. A coach wants to know how much of that ceiling shows up on Sundays, and for whom. For each rookie I compare two numbers: top speed in the Combine 40-yard dash and top speed in NFL games. Next Gen Stats already publish game top speeds in mph every week (for example [the fastest ball carriers](https://www.foxsports.com/stories/nfl/who-10-fastest-players-nfl-next-gen-stats-era)). The Combine tracking makes it possible to put a rookie's own Combine number next to his game number.

## Why I look at games: the first result was a null result

I first asked a different question: does Combine tracking predict NFL results better than the stopwatch, size and draft slot? I tested pass-rush get-off (103 players), pressure rate and receiver separation (112 players) with cross-validation, bootstrap intervals and a hold-out by draft class. Figure 1 shows all 17 checks: 14 intervals include zero, the other 3 are negative. The Combine tracking agrees with the stopwatch (tracked 40 time against official 40 time: correlation 0.935), but it adds nothing to it as a predictor of those outcomes. That sent me to the game tracking, where the same rookies move at full NFL speed.

![Figure 1](docs/fig_gains.png)

**Figure 1.** Gain in out-of-fold R² from adding Combine tracking to stopwatch, size and draft slot. All 17 checks of the earlier analysis (version 8 of the public notebook, also analysis_v5 in the repository).

## Plan written before the numbers

The notebook starts with a plan written before any game number was computed.

- **H1.** Game top speed rises with Combine top speed within a position (rank correlation above 0.3).
- **H2.** The share of Combine speed reached in games is highest for WR and DB and lowest for OL and DL.
- **H3.** The part of game speed that Combine speed, 40 time, weight and position do not explain is stable from week to week (reliability above 0.5). If not, it is noise.

**Metrics.** Combine top speed is the highest speed of the best 40-yard dash attempt. Game top speed is the mean of a player's 5 fastest plays, measured from the snap. A speed counts only if the player holds it for three consecutive frames, which removes tracking glitches. The **residual** is game top speed minus the prediction from Combine top speed, 40 time, weight and detailed position (ridge model, cross-fitted by player). It answers: who is faster in games than his Combine numbers say. Sample: rookies from the 2023, 2024 and 2025 classes with a tracked 40-yard dash and at least 100 tracked plays, 336 players. I ran a pilot on two weeks per season first.

**Changes after the pilot** (the pilot showed a center at 10 yards per second, which is a tracking error): plays are dropped if the peak is above 11.5 yards per second or above 1.15 times the player's own Combine top speed (8 of 311,980 player-plays), and the residual model uses detailed positions. **Added after the first full run:** checks for the objection that the residual is role and not ability (different seasons, skill positions only, and a last section on role and production, written down before its numbers were computed). All of it is in the notebook.

## Result 1: almost nobody reaches the Combine number

![Figure 2](docs/fig_speed_main.png)

**Figure 2.** One dot per rookie. Dashed line: game speed equals Combine speed. 335 of 336 players are below it. The one near the line is a center; I treat that point with caution.

Rank correlation between Combine and game top speed, position removed: **0.49** [0.40, 0.56]. H1 holds: faster testers play faster.

| Position | Players | Combine top speed (mph) | Game top speed (mph) | Share of Combine speed |
|---|---|---|---|---|
| WR | 68 | 22.8 | 19.9 | 87% |
| DB | 84 | 22.6 | 19.6 | 87% |
| TE | 21 | 21.5 | 17.9 | 83% |
| LB (incl. OLB) | 18 | 21.7 | 17.6 | 81% |
| DL | 61 | 20.3 | 15.4 | 76% |
| OL | 84 | 19.3 | 13.7 | 71% |

H2 holds in the order I predicted. The 95% intervals are about one point wide, except for the small TE and LB groups (Figure 3, left). Receivers and defensive backs run close to their ceiling because their job asks for open-field speed. Linemen rarely get the space.

## Result 2: the part nobody predicted is stable

![Figure 3](docs/fig_speed_groups.png)

**Figure 3.** Left: share of the Combine ceiling reached in games. Right: stability of game top speed (grey) and of the residual (blue).

Split by odd and even weeks, the residual has reliability **0.85** [0.81, 0.88] (Spearman-Brown). First half against second half of a player's games: 0.83 [0.79, 0.87]. H3 holds. A residual could still be role: a player used on deep routes looks fast every week. Two checks:

- **Different seasons.** For players with 50 or more plays in both seasons, the rank correlation of the residual is 0.50 (2023 vs 2024, 107 players, [0.33, 0.64]), 0.63 (2024 vs 2025, 198 players, [0.53, 0.72]) and 0.42 (2023 vs 2025, 92 players, [0.21, 0.59]). The situation changed between seasons, and the residual mostly stayed.
- **Skill positions only** (WR, DB, TE, LB, 191 players): reliability 0.86 [0.81, 0.90] by parity and 0.85 by halves.

The result does not depend on my choices: with the mean of the top 3, 5 or 10 plays and with 60, 100 or 200 minimum plays, the residual reliability is between 0.77 and 0.91 in all 9 variants (notebook, section 5).

## Named examples

Receivers and defensive backs with the highest and lowest residual among their position group (three of each shown):

| Player | Combine (mph) | Game (mph) | Share |
|---|---|---|---|
| Brian Thomas, WR | 23.6 | 21.6 | 92% |
| Marvin Mims, WR | 22.8 | 21.3 | 93% |
| Jordan Battle, S | 22.7 | 21.0 | 93% |
| Deonte Banks, CB | 22.9 | 21.2 | 93% |
| Justin Shorter, WR | 23.0 | 18.4 | 80% |
| Jacob Cowing, WR | 22.8 | 19.1 | 84% |
| M.J. Devonshire, CB | 22.9 | 17.7 | 77% |
| Daequan Hardy, CB | 23.2 | 18.1 | 78% |

Two corners can both test at 23 mph, and one reaches 21 mph in games while the other reaches 18.

## Result 3: is it role, and does it predict production?

**Role.** The play situation (alignment, route, coverage, formation, down) explains 57% of the variance of a single play's peak speed (cross-validated by player). I removed it from every play and repeated the reliability. Across all 336 players it falls from 0.85 to **0.77** [0.71, 0.82]. Inside WR it is 0.87 raw and 0.67 [0.46, 0.81] adjusted, inside DB 0.84 and 0.71 [0.54, 0.82], inside the defensive line 0.83 and 0.78. By most common alignment (adjusted): cornerback 0.75, edge 0.90, guard 0.90, high safety 0.73, wide receiver 0.62. So role explains part of the stability, not most of it.

**Production.** I tested whether the residual in one season predicts the next season (2023 to 2024 and 2024 to 2025, stacked). Outcomes: WR separation at pass forward (62 pairs, 43 players, adjusted for route, coverage, cushion and formation) and, for DBs, expected points added on pass plays where the player had a coverage assignment (51 pairs, 40 players). The data has no per-defender target, so the DB outcome is a team play result and a weak measure. Pre-registered direction: WR positive, DB negative.

- WR: rank correlation 0.08 [-0.16, 0.34]; WR and TE together 0.21 [-0.05, 0.40].
- DB: -0.04 [-0.33, 0.30] (right sign, no signal), -0.09 [-0.40, 0.24] without the team term.
- With role and position controls the partial correlations are -0.02 (WR), 0.11 (WR+TE) and -0.05 (DB). The out-of-fold R2 gain from adding the residual is zero or negative (WR -0.013 [-0.022, -0.004]).

**No link in the pre-registered test.** One variant, where the residual itself is first adjusted for role, shows WR 0.30 [0.05, 0.50] (partial 0.27), but the R2 gain is 0.04 [-0.03, 0.07], it came after the null, and the sample is 43 players. I treat it as a lead for more seasons, not as a finding. The stability stands; its link to production is not shown.

## What a team can do with it

1. **Read a Combine speed with a position benchmark.** A DB at 93% of his Combine speed (Battle, Banks) shows his speed on the field. A DB at 77 to 78% (Devonshire, Hardy) does not, and the stopwatch alone cannot tell a scout why: coverage role, technique or opportunity.
2. **Use game speed as a second number.** The residual is stable, and even the mean of a player's top 3 plays gives a reliability of 0.80, so a short sample already ranks players.
3. **Look for the player the stopwatch undersold**, for example a linebacker or tight end with a residual above the position norm, before a contract or role decision.

## Limitations

- **Top speed is not football skill.** The residual did not predict next-season receiver separation or coverage results (samples of 43 and 40 players, wide intervals, so a small link is not excluded). The earlier pass-rush test was also null.
- **Role and opportunity.** The residual includes how a player is used. The season check and the play adjustment lower this concern but cannot remove it, especially for linemen and for edge rushers listed as linebackers.
- **Small groups.** TE (21) and LB (18) have wide intervals.
- **Rookies only.** The data has rookie classes 2023 to 2025. Combine top speed comes from the 40-yard dash only.
- **Tracking errors.** I removed 8 implausible player-plays by a rule fixed before the full run.
- **Choices after seeing results** are listed above. The earlier null result and its hold-out by draft class were seen before this question was chosen.

## Reproducibility

Every number comes from the public notebook (https://www.kaggle.com/code/mykytaalkhanov/combine-tracking-vs-pass-rush-get-off), which runs end to end in about 75 seconds and prints the tables and a SHA-256 of its results file. Figures 2 and 3 are redrawn from the printed numbers by `tools/make_figs_v6.py` in https://github.com/niki4on/bdb2027-combine-to-nfl. Figure 1 and the null result come from version 8 of the same notebook (choose it in the version history; code also in the repository as analysis_v5). Version 12 is the one for this question (analysis_v6).
