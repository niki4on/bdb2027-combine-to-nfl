# Redraws the two v6 figures outside Kaggle from numbers printed by the notebook (analysis_v6, version 11).
# docs/v6_points.txt = the "points" string printed by the notebook; sha256 must be 5edc13d1b49096a2...
import hashlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
raw = open("docs/v6_points.txt").read()
assert hashlib.sha256(raw.encode()).hexdigest().startswith("5edc13d1b49096a2")
G = pd.DataFrame([x.split(",") for x in raw.split(";")], columns=["comb_top", "game_top", "grp"]).astype({"comb_top": float, "game_top": float})
MPH = 2.0455
COL = {"WR": "#2B6CB0", "DB": "#38A169", "TE": "#805AD5", "LB": "#DD6B20", "DL": "#C53030", "OL": "#4A5568"}
lab = [("Jared Verse", "OLB", 10.88, 10.14), ("Byron Young", "OLB", 11.42, 10.04), ("Jordan Battle", "SS", 11.09, 10.26), ("Tucker Kraft", "TE", 10.48, 9.42),
       ("Daequan Hardy", "CB", 11.32, 8.83), ("M.J. Devonshire", "CB", 11.20, 8.65), ("Kyle Kennard", "OLB", 10.38, 7.24), ("Mohamed Kamara", "OLB", 10.67, 7.12)]
fig, ax = plt.subplots(figsize=(8.6, 6.6))
ax.plot([14, 24], [14, 24], color="k", lw=1, ls="--"); ax.text(17.5, 18.55, "game speed = Combine speed", rotation=27, fontsize=9)
for g, s in G.groupby("grp"):
    ax.scatter(s.comb_top * MPH, s.game_top * MPH, s=16, alpha=.75, color=COL[g], label="%s (%d)" % (g, len(s)))
OFF = {"Jordan Battle": (-40, 18), "Jared Verse": (-105, -14), "Byron Young": (-30, 10), "Tucker Kraft": (-20, 8), "Daequan Hardy": (6, 4), "M.J. Devonshire": (6, -10), "Kyle Kennard": (6, -3), "Mohamed Kamara": (6, -10)}
for n, p, a, b in lab:
    ax.annotate("%s (%s)" % (n, p), (a * MPH, b * MPH), fontsize=7.5, xytext=OFF[n], textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=.5, color="#666"))
ax.set_xlabel("Top speed in the Combine 40-yard dash (mph)"); ax.set_ylabel("Top speed in NFL games, mean of 5 fastest plays (mph)")
ax.set_title("Almost every rookie is slower in games than at the Combine,\nand the gap depends on position", fontsize=11)
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2); ax.set_xlim(17.2, 24.2); ax.set_ylim(8.5, 24.2)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("docs/fig_speed_main.png", dpi=130); plt.close()

H2 = pd.DataFrame([("WR", 68, .873, .866, .879), ("DB", 84, .867, .859, .876), ("TE", 21, .829, .817, .844), ("LB", 18, .808, .773, .837), ("DL", 61, .763, .748, .775), ("OL", 84, .708, .693, .724)],
                  columns=["group", "n", "share", "lo", "hi"]).sort_values("share")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
ax[0].barh(H2.group, H2.share * 100, color=[COL[g] for g in H2.group])
ax[0].errorbar(H2.share * 100, range(len(H2)), xerr=[(H2.share - H2.lo) * 100, (H2.hi - H2.share) * 100], fmt="none", color="k", capsize=3)
ax[0].set_xlabel("Game top speed as % of Combine top speed (mean, 95% bootstrap interval)"); ax[0].set_xlim(40, 100)
for i, n in enumerate(H2.n): ax[0].text(41, i, "n=%d" % n, va="center", fontsize=8, color="w")
ax[0].set_title("Share of the Combine ceiling reached in games", fontsize=10)
st = pd.DataFrame([("Odd vs even weeks", .976, .851, .807, .883), ("First vs second half", .972, .832, .785, .870), ("Different seasons (2024 vs 2025)", np.nan, .633, .534, .719)],
                  columns=["k", "raw", "res", "lo", "hi"])
xs = np.arange(len(st)); w = .35
ax[1].bar(xs[:2] - w / 2, st.raw[:2], w, color="#A0AEC0", label="Game top speed (raw)")
ax[1].bar(xs[:2] + w / 2, st.res[:2], w, color="#2B6CB0", label="Residual: faster than Combine numbers predict")
ax[1].bar(xs[2] + w / 2, st.res[2], w, color="#2B6CB0")
ax[1].errorbar(xs + w / 2, st.res, yerr=[st.res - st.lo, st.hi - st.res], fmt="none", color="k", capsize=3)
ax[1].set_xticks(xs); ax[1].set_xticklabels(["Odd vs even\nweeks", "First vs second\nhalf", "Season 2024\nvs 2025*"], fontsize=9); ax[1].set_ylim(0, 1.25); ax[1].axhline(.5, color="k", lw=.8, ls=":")
ax[1].set_ylabel("Reliability (split-halves) / rank correlation (seasons)"); ax[1].legend(fontsize=8, frameon=False, loc="upper left"); ax[1].set_title("Is it stable from week to week and season to season?", fontsize=10)
ax[1].text(2.4, .03, "*rank correlation of residuals,\nno Spearman-Brown", fontsize=7, ha="right")
for a in ax:
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("docs/fig_speed_groups.png", dpi=130); plt.close()
