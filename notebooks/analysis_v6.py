# %% [markdown]
# # Who plays faster than the stopwatch said? Combine top speed vs game top speed (v6)
#
# ## Question
# A scout reads a Combine speed number as a ceiling. In games the rookie rarely runs at that ceiling. **Which players, and at which positions, reach a larger share of their Combine top speed in NFL games, and is that stable from week to week?** If it is stable, it is a property of the player, and a team can use it.
#
# ## Pre-registered plan (written before any in-game number was computed)
# **Hypotheses.**
# * H1. In-game top speed rises with Combine top speed within a position group (rank correlation above 0.3).
# * H2. The share of Combine top speed reached in games differs by position group: highest for WR and DB, lowest for OL and DL.
# * H3. The part of in-game top speed that Combine speed, 40 time, weight and position do not explain is stable from week to week (split-half reliability above 0.5). If it is not, it is noise and I will say so.
#
# **Metrics.**
# * Combine top speed = highest speed (yards per second) of the best 40-yard dash attempt in the Combine tracking. A speed counts only if the player held it for three consecutive frames (minimum of three neighbouring frames), which removes tracking glitches.
# * Game top speed = mean of the player's 5 highest per-play peak speeds, measured from the ball snap to the end of each play, with the same 3-frame rule.
# * Speed share = game top speed / Combine top speed. Speed gap = game top speed - Combine top speed.
# * Residual speed = game top speed minus its prediction from Combine top speed, 40 time, weight and position group (ridge, 10-fold cross-fitted by player). It answers: who is faster in games than his Combine numbers predict.
#
# **Sample.** Rookies from the 2023, 2024 and 2025 classes with a tracked 40-yard dash and at least 100 tracked plays. Sensitivity: 60 and 200 plays, and the mean of the top 3 and top 10 plays instead of top 5.
#
# **Check of H3.** Split each player's games by game-week parity (odd weeks vs even weeks) and also into first and second half of the games. Correlate the residual speed of the two halves, apply Spearman-Brown to the parity split, and report all of it.
#
# **Order of work.** Pilot on weeks 1 and 2 of each season to test the code and the units. Then all data, once, with these definitions.
#
# **Changes made after the pilot (before the full run), because of what the pilot showed.**
# 1. The pilot listed a center at 10.0 yards per second and a raw peak of 12.6, which is a tracking error, not a center. Rule added: a player-play is dropped if its sustained peak is above 11.5 yards per second, or above 1.15 times the player's own Combine top speed.
# 2. The residual model uses the detailed position (C, G, T, DE, DT, OLB, CB, FS, SS and so on) instead of the 8 groups, because the pilot residuals still looked like role (long snappers and slot receivers).
# The pilot stability numbers are not used anywhere in the text.

# %%
import os, glob, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
PILOT = False  # the pilot (2 weeks per season, commit 3fea21e) set this to True
ROOT = os.environ.get("BDB_ROOT", "/kaggle/input")
files = sorted(glob.glob(ROOT + "/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
pl = rd("players.csv"); cr = rd("combine_results.csv"); games = rd("games.csv")
GROUP = {"WR": "WR", "TE": "TE", "RB": "RB", "FB": "RB", "QB": "QB", "G": "OL", "T": "OL", "C": "OL", "OT": "OL", "OG": "OL",
         "DE": "DL", "DT": "DL", "NT": "DL", "OLB": "LB", "ILB": "LB", "MLB": "LB", "LB": "LB",
         "CB": "DB", "SS": "DB", "FS": "DB", "S": "DB", "DB": "DB"}
pl["grp"] = pl.nfl_position.map(GROUP).fillna("OTHER")
print("position groups:", pl.grp.value_counts().to_dict())

def sustained(s, key):
    """speed that holds for 3 consecutive frames inside one (player, play): min of the frame and its two neighbours."""
    prev = np.roll(s, 1); nxt = np.roll(s, -1)
    kp = np.roll(key, 1) == key; kn = np.roll(key, -1) == key
    prev = np.where(kp, prev, s); nxt = np.where(kn, nxt, s)
    return np.minimum(np.minimum(prev, s), nxt)

# %% [markdown]
# ## 1. Combine top speed (40-yard dash)

# %%
ct = rd("combine_tracking.csv", usecols=["nfl_id", "entity_type", "drill_name", "attempt", "s"])
d = ct[(ct.drill_name == "FORTY_YARD_DASH") & (ct.entity_type == "PLAYER")].reset_index(drop=True)
key = (d.nfl_id.astype("int64") * 100 + d.attempt.astype("int64")).values
d["s3"] = sustained(d.s.values.astype("float64"), key)
comb = d.groupby(["nfl_id", "attempt"]).s3.max().reset_index().groupby("nfl_id").s3.max().rename("comb_top").reset_index()
comb = comb.merge(cr[["nfl_id", "forty", "combine_weight", "draft_pick"]] if "draft_pick" in cr.columns else cr[["nfl_id", "forty", "combine_weight"]], on="nfl_id", how="left")
print("players with Combine top speed:", len(comb)); print(comb.comb_top.describe().round(2).to_dict())
print("corr comb_top vs official forty:", round(comb[["comb_top", "forty"]].corr(method="spearman").iloc[0, 1], 3))

# %% [markdown]
# ## 2. Game top speed: one number per player and play

# %%
wk = games.set_index("game_id")[["season", "week"]]
rows = []
for season in (2023, 2024, 2025):
    p = [q for q in files if "game_tracking_%d" % season in q]
    if not p: continue
    g = pd.read_csv(p[0], usecols=["game_id", "play_id", "nfl_id", "s", "event"], dtype={"s": "float32"})
    if PILOT:
        gm = wk[(wk.season == season) & (wk.week <= 2)].index
        g = g[g.game_id.isin(gm)]
        if len(g) == 0: continue
    g["pk"] = g.game_id.astype("int64") * 10000 + g.play_id.astype("int64")
    g["fr"] = g.groupby(["pk", "nfl_id"]).cumcount()
    snap = g.loc[g.event == "ball_snap"].groupby("pk").fr.min().rename("snap_fr")
    g = g.merge(snap, left_on="pk", right_index=True, how="inner")
    g = g[g.fr >= g.snap_fr].reset_index(drop=True)
    g["s3"] = sustained(g.s.values.astype("float64"), g.pk.values * 100000 + g.nfl_id.values)
    pk = g.groupby(["game_id", "play_id", "nfl_id"]).agg(peak=("s3", "max"), frames=("s3", "size")).reset_index()
    pk["season"] = season
    rows.append(pk); print(season, "rows", len(g), "player-plays", len(pk)); del g
PK = pd.concat(rows, ignore_index=True).merge(wk.reset_index(), on=["game_id", "season"]).merge(pl[["nfl_id", "display_name", "nfl_position", "grp"]], on="nfl_id")
PK = PK[PK.frames >= 20]  # at least 2 seconds after the snap
PK = PK.merge(comb[["nfl_id", "comb_top"]], on="nfl_id", how="left")
bad = (PK.peak > 11.5) | (PK.peak > 1.15 * PK.comb_top)
print("dropped as tracking errors: %d of %d player-plays (%.2f%%)" % (bad.sum(), len(PK), 100 * bad.mean()))
PK = PK[~bad].drop(columns="comb_top")
print("player-plays:", len(PK), "players:", PK.nfl_id.nunique())
print("per-play peak quantiles:", PK.peak.quantile([.5, .9, .99, 1]).round(2).to_dict())

# %% [markdown]
# ## 3. One game top speed per player

# %%
def topk(x, k): 
    v = np.sort(np.asarray(x))[::-1]; return float(v[:k].mean()) if len(v) >= k else np.nan
def table(P, k=5, minp=100):
    a = P.groupby("nfl_id").agg(plays=("peak", "size"), game_top=("peak", lambda x: topk(x, k))).reset_index()
    return a[a.plays >= minp]
MINP = 20 if PILOT else 100
G = table(PK, 5, MINP).merge(comb, on="nfl_id").merge(pl[["nfl_id", "display_name", "nfl_position", "grp", "draft_year"] if "draft_year" in pl.columns else ["nfl_id", "display_name", "nfl_position", "grp"]], on="nfl_id")
G["share"] = G.game_top / G.comb_top; G["gap"] = G.game_top - G.comb_top
print("players in sample:", len(G)); print(G.groupby("grp").agg(n=("nfl_id", "size"), comb=("comb_top", "mean"), game=("game_top", "mean"), share=("share", "mean")).round(2).to_string())

# %% [markdown]
# ## 4. H1 and H2: how close to the Combine ceiling, by position group

# %%
def boot_ci(x, f=np.mean, B=500, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x); 
    v = [f(x[r.integers(0, len(x), len(x))]) for _ in range(B)]; return np.percentile(v, [2.5, 97.5])
G["comb_d"] = G.comb_top - G.groupby("grp").comb_top.transform("mean"); G["game_d"] = G.game_top - G.groupby("grp").game_top.transform("mean")
rho = spearmanr(G.comb_d, G.game_d)[0]
rr = np.random.default_rng(1); idx = np.arange(len(G)); bs = [spearmanr(G.comb_d.values[i], G.game_d.values[i])[0] for i in (rr.integers(0, len(G), len(G)) for _ in range(500))]
print("H1 all (position-detrended): rho %.3f [%.3f, %.3f] n=%d" % (rho, *np.percentile(bs, [2.5, 97.5]), len(G)))
H2 = []
for gname, s in G.groupby("grp"):
    if len(s) < 8: continue
    lo, hi = boot_ci(s.share.values)
    rg = spearmanr(s.comb_top, s.game_top)[0]
    H2.append(dict(group=gname, n=len(s), comb=s.comb_top.mean(), game=s.game_top.mean(), share=s.share.mean(), lo=lo, hi=hi, rho_within=rg))
H2 = pd.DataFrame(H2).sort_values("share", ascending=False); print(H2.round(3).to_string(index=False))

# %% [markdown]
# ## 5. H3: is the residual speed stable?

# %%
def residuals(G, feats, seed=0):
    X = G[feats].copy(); X = pd.concat([X, pd.get_dummies(G.nfl_position, dtype=float)], axis=1)
    X = X.fillna(X.median()).fillna(0.0); X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    y = G.game_top.values; pred = np.zeros(len(G))
    for tr, te in GroupKFold(10).split(X, y, G.nfl_id.values):
        m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X.iloc[tr], y[tr]); pred[te] = m.predict(X.iloc[te])
    return pred
FEATS = ["comb_top", "forty", "combine_weight"]
G["pred"] = residuals(G, FEATS); G["resid"] = G.game_top - G.pred
print("cross-fitted R2 of game top speed: %.3f" % (1 - ((G.game_top - G.pred) ** 2).sum() / ((G.game_top - G.game_top.mean()) ** 2).sum()))
print("residual SD (yd/s): %.3f" % G.resid.std())

def split_stab(P, G, how, k=5):
    if how == "parity": a = P.week % 2 == 1
    else:
        P = P.assign(t=P.season * 100 + P.week); a = P.t <= P.groupby("nfl_id").t.transform("median")
    out = []
    for h in (a, ~a):
        t = P[h].groupby("nfl_id").peak.apply(lambda x: topk(x, k)).rename("v").reset_index()
        out.append(t)
    m = G[["nfl_id", "pred", "grp"]].merge(out[0], on="nfl_id").merge(out[1], on="nfl_id", suffixes=("_a", "_b")).dropna()
    ra = (m.v_a - m.pred).values; rb = (m.v_b - m.pred).values
    r = spearmanr(ra, rb)[0]; rraw = spearmanr(m.v_a, m.v_b)[0]
    sb = lambda r: 2 * r / (1 + r)
    rs = np.random.default_rng(2); bs = []; 
    for _ in range(500):
        i = rs.integers(0, len(m), len(m)); bs.append(sb(spearmanr(ra[i], rb[i])[0]))
    return dict(split=how, n=len(m), raw_half_corr=rraw, raw_sb=sb(rraw), resid_half_corr=r, resid_sb=sb(r), resid_sb_lo=np.percentile(bs, 2.5), resid_sb_hi=np.percentile(bs, 97.5))
STAB = [split_stab(PK, G, "parity"), split_stab(PK, G, "first vs second half")]
print(pd.DataFrame(STAB).round(3).to_string(index=False))
# k and minimum-plays sensitivity of the parity reliability
SENS = []
for k in (3, 5, 10):
    for mp in ((10, 20) if PILOT else (60, 100, 200)):
        Gs = table(PK, k, mp).merge(comb, on="nfl_id").merge(pl[["nfl_id", "grp", "nfl_position"]], on="nfl_id")
        if len(Gs) < 20: continue
        Gs["pred"] = residuals(Gs, FEATS); st = split_stab(PK, Gs, "parity", k); st.update(k=k, min_plays=mp); SENS.append(st)
SENS = pd.DataFrame(SENS); print(SENS[["k", "min_plays", "n", "raw_sb", "resid_sb", "resid_sb_lo", "resid_sb_hi"]].round(3).to_string(index=False))

# %% [markdown]
# ## 6. Named examples

# %%
ex = G.sort_values("resid", ascending=False)
cols = ["display_name", "nfl_position", "comb_top", "game_top", "share", "resid"]
print("Faster in games than the Combine numbers predict:"); print(ex.head(8)[cols].round(2).to_string(index=False))
print("Slower in games than the Combine numbers predict:"); print(ex.tail(8)[cols].round(2).to_string(index=False))
print("Highest share of Combine top speed:"); print(G.sort_values("share", ascending=False).head(5)[cols].round(2).to_string(index=False))
print("Players with game top speed above Combine top speed: %d of %d" % ((G.gap > 0).sum(), len(G)))

# %% [markdown]
# ## 6b. Added after the first full run (not in the plan above)
# The first full run (version 9 of this notebook) showed a residual reliability of 0.85 by odd and even weeks. A reviewer can object that this is role, not athletic ability: a player who is used on long routes or in deep coverage will show a high residual in every week. Three extra checks, all run once and all shown:
# (a) the same residual in different seasons, where the situation changes; (b) the stability for WR, DB, TE and LB only, where top speed is part of the job; (c) named examples within WR and DB.

# %%
def boot_sp(a, b, B=500, seed=3):
    r = np.random.default_rng(seed); n = len(a); v = []
    for _ in range(B):
        i = r.integers(0, n, n); v.append(spearmanr(a[i], b[i])[0])
    return spearmanr(a, b)[0], *np.percentile(v, [2.5, 97.5])
ST = PK.groupby(["nfl_id", "season"]).peak.agg(plays="size", v=lambda x: topk(x, 5)).reset_index()
ST = ST[ST.plays >= 50].merge(G[["nfl_id", "pred", "grp"]], on="nfl_id"); ST["r"] = ST.v - ST.pred
W = ST.pivot(index="nfl_id", columns="season", values="r"); WV = ST.pivot(index="nfl_id", columns="season", values="v")
SEAS = []
for a_, b_ in ((2023, 2024), (2024, 2025), (2023, 2025)):
    if a_ in W and b_ in W:
        m_ = W[[a_, b_]].dropna()
        if len(m_) >= 15:
            rr_, lo_, hi_ = boot_sp(m_[a_].values, m_[b_].values); rv_ = spearmanr(WV.loc[m_.index, a_], WV.loc[m_.index, b_])[0]
            SEAS.append(dict(seasons="%d vs %d" % (a_, b_), n=len(m_), resid_rho=rr_, lo=lo_, hi=hi_, raw_rho=rv_))
SEAS = pd.DataFrame(SEAS); print("Residual speed in different seasons (50+ plays in both):"); print(SEAS.round(3).to_string(index=False))
SK = G[G.grp.isin(["WR", "DB", "TE", "LB"])].copy()
SK["pred"] = residuals(SK, FEATS); SKSTAB = split_stab(PK, SK, "parity"); SKSTAB2 = split_stab(PK, SK, "first vs second half")
print("WR, DB, TE, LB only (n=%d):" % len(SK)); print(pd.DataFrame([SKSTAB, SKSTAB2]).round(3).to_string(index=False))
SK["resid"] = SK.game_top - SK.pred
for gname in ("WR", "DB"):
    e_ = SK[SK.grp == gname].sort_values("resid", ascending=False)
    print(gname, "faster than predicted:"); print(e_.head(5)[["display_name", "nfl_position", "comb_top", "game_top", "share", "resid"]].round(2).to_string(index=False))
    print(gname, "slower than predicted:"); print(e_.tail(5)[["display_name", "nfl_position", "comb_top", "game_top", "share", "resid"]].round(2).to_string(index=False))

# %% [markdown]
# ## 7. Figures (saved as files in the notebook output)

# %%
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
MPH = 2.0455  # yards per second to miles per hour
COL = {"WR": "#2B6CB0", "DB": "#38A169", "RB": "#D69E2E", "TE": "#805AD5", "QB": "#A0AEC0", "LB": "#DD6B20", "DL": "#C53030", "OL": "#4A5568", "OTHER": "#CBD5E0"}
fig, ax = plt.subplots(figsize=(8.6, 6.6))
lim = (G.comb_top.min() * MPH - 0.5, G.comb_top.max() * MPH + 0.5)
ax.plot([10, 24], [10, 24], color="k", lw=1, ls="--"); ax.text(18.2, 19.3, "game speed = Combine speed", rotation=33, fontsize=9)
for gname, s_ in G.groupby("grp"):
    ax.scatter(s_.comb_top * MPH, s_.game_top * MPH, s=16, alpha=.75, color=COL.get(gname, "#999"), label="%s (%d)" % (gname, len(s_)))
exs = SK.sort_values("resid", ascending=False); lab = pd.concat([exs.head(4), exs.tail(4)])  # labelled: WR, DB, TE, LB
for _, r_ in lab.iterrows():
    ax.annotate(r_.display_name + " (" + r_.nfl_position + ")", (r_.comb_top * MPH, r_.game_top * MPH), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("Top speed in the Combine 40-yard dash (mph)"); ax.set_ylabel("Top speed in NFL games, mean of 5 fastest plays (mph)")
ax.set_title("Almost every rookie is slower in games than at the Combine,\nand the gap depends on position", fontsize=11)
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2); ax.set_xlim(*(max(lim[0], 14), 24)); ax.set_ylim(6, 24)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("fig_main_v6.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
Hs = H2.sort_values("share")
ax[0].barh(Hs.group, Hs.share * 100, color=[COL.get(g_, "#999") for g_ in Hs.group]); 
ax[0].errorbar(Hs.share * 100, range(len(Hs)), xerr=[(Hs.share - Hs.lo) * 100, (Hs.hi - Hs.share) * 100], fmt="none", color="k", capsize=3)
ax[0].set_xlabel("Game top speed as % of Combine top speed (mean, 95% bootstrap interval)"); ax[0].set_xlim(40, 105)
for i, (n_, v_) in enumerate(zip(Hs.n, Hs.share)): ax[0].text(41, i, "n=%d" % n_, va="center", fontsize=8, color="w")
ax[0].set_title("Share of the Combine ceiling reached in games", fontsize=10)
St = pd.DataFrame(STAB); xs = np.arange(len(St)); w = .35
ax[1].bar(xs - w / 2, St.raw_sb, w, color="#A0AEC0", label="Game top speed (raw)")
ax[1].bar(xs + w / 2, St.resid_sb, w, color="#2B6CB0", label="Residual: faster than Combine numbers predict")
ax[1].errorbar(xs + w / 2, St.resid_sb, yerr=[St.resid_sb - St.resid_sb_lo, St.resid_sb_hi - St.resid_sb], fmt="none", color="k", capsize=3)
ax[1].set_xticks(xs); ax[1].set_xticklabels(["Odd vs even weeks", "First vs second half"]); ax[1].set_ylim(0, 1.05); ax[1].axhline(.5, color="k", lw=.8, ls=":")
ax[1].set_ylabel("Split-half reliability (Spearman-Brown)"); ax[1].legend(fontsize=8, frameon=False, loc="lower right"); ax[1].set_title("Is it stable from week to week?", fontsize=10)
for a_ in ax:
    for sp in ("top", "right"): a_.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("fig_position_stability_v6.png", dpi=130); plt.close()
print("figures saved:", [f for f in os.listdir(".") if f.endswith(".png")])

# %% [markdown]
# ## 8. Plot data (so the figures can be redrawn outside Kaggle)
# One line per player: Combine top speed, game top speed (yards per second) and position group. The labelled players of the main figure follow.

# %%
pts = ";".join("%.2f,%.2f,%s" % (a_, b_, g_) for a_, b_, g_ in zip(G.comb_top, G.game_top, G.grp))
print("points sha256:", hashlib.sha256(pts.encode()).hexdigest(), "n =", len(G))
for i_ in range(0, len(pts), 900): print("P%d:" % (i_ // 900) + pts[i_:i_ + 900])
print("labelled:", "|".join("%s,%s,%.2f,%.2f" % (r_.display_name, r_.nfl_position, r_.comb_top, r_.game_top) for _, r_ in lab.iterrows()))

# %%
res = dict(seasons=SEAS.round(4).to_dict("records"), skill_stab=[SKSTAB, SKSTAB2], pilot=PILOT, n_players=int(len(G)), h1_rho=float(rho), h2=H2.round(4).to_dict("records"), stab=STAB, sens=SENS.round(4).to_dict("records"),
           examples_up=ex.head(8)[cols].round(3).to_dict("records"), examples_down=ex.tail(8)[cols].round(3).to_dict("records"))
js = json.dumps(res, default=float); h = hashlib.sha256(js.encode()).hexdigest(); print("sha256:", h)
open("results_v6.json", "w").write(js)
