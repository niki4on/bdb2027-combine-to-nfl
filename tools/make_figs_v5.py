# Draws docs/fig_gains.png and docs/fig_main.png from numbers printed by the Kaggle notebook run
# (analysis_v5, commit 775f392, sha256 de30de82...). No data is recomputed here.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, GREY = "#2B6CB0", "#D9822B", "#555555"
# (label, gain, lo, hi, group)
rows = [
 ("Get-off, main (n=103)", -.006, -.066, .052, "get-off"),
 ("Get-off, 25+ snaps (114)", .003, -.047, .045, "get-off"),
 ("Get-off, 100+ snaps (85)", .020, -.047, .090, "get-off"),
 ("Get-off, edge only (57)", .049, -.100, .206, "get-off"),
 ("Get-off, interior only (51)", -.026, -.121, .088, "get-off"),
 ("Get-off, all positions 50+ (105)", -.036, -.096, .032, "get-off"),
 ("Get-off, all positions 25+ (118)", -.020, -.087, .046, "get-off"),
 ("Get-off, play-context adjusted (103)", -.045, -.084, -.002, "get-off"),
 ("Pressure, main (103)", .027, -.034, .096, "pressure"),
 ("Pressure, 25+ snaps (114)", -.009, -.052, .038, "pressure"),
 ("Pressure, 100+ snaps (85)", .005, -.069, .082, "pressure"),
 ("Pressure, edge only (57)", -.012, -.123, .115, "pressure"),
 ("Pressure, interior only (51)", -.018, -.103, .036, "pressure"),
 ("Pressure, all positions 50+ (105)", .014, -.050, .089, "pressure"),
 ("Pressure, all positions 25+ (118)", -.033, -.079, .020, "pressure"),
 ("Receivers WR+TE, adjusted separation (112)", -.035, -.062, -.006, "recv"),
 ("Receivers WR only (80)", -.058, -.095, -.011, "recv"),
]
col = {"get-off": BLUE, "pressure": ORANGE, "recv": GREY}
fig, ax = plt.subplots(figsize=(9, 6.2))
for i, (l, g, lo, hi, k) in enumerate(rows[::-1]):
    ax.plot([lo, hi], [i, i], color=col[k], lw=2.2); ax.plot(g, i, "o", color=col[k], ms=6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("Gain in out-of-fold R² from adding Combine tracking (95% bootstrap interval)")
ax.set_title("Tracking adds nothing consistent: 17 checks, 14 intervals include zero,\nthe 3 that exclude zero are all negative", fontsize=11)
for k, n in (("get-off", "Pass rusher get-off"), ("pressure", "Pressure rate"), ("recv", "Receiver separation")):
    ax.plot([], [], color=col[k], lw=3, label=n)
ax.legend(loc="lower right", fontsize=9, frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("docs/fig_gains.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
f = [("Combine weight", .525, .387, .643), ("10-yd split", .392, .173, .560), ("Broad jump", -.365, -.532, -.166),
     ("40 time", .361, .146, .535), ("Run-the-hoop, dist. 2 s", -.304, -.445, -.133), ("Run-the-hoop, speed 2 s", -.276, -.472, -.071),
     ("Four-bag, speed 2 s", -.248, -.409, -.085), ("Body-control, dist. 2 s", -.244, -.414, -.033), ("Vertical", -.221, -.418, -.004)][::-1]
for i, (a, r, lo, hi) in enumerate(f):
    c = BLUE if a in ("Combine weight", "10-yd split", "Broad jump", "40 time", "Vertical") else ORANGE
    ax[0].plot([lo, hi], [i, i], color=c, lw=2.2); ax[0].plot(r, i, "o", color=c)
ax[0].set_yticks(range(len(f))); ax[0].set_yticklabels([x[0] for x in f]); ax[0].axvline(0, color="k", lw=.8)
ax[0].set_xlabel("Rank correlation with get-off (position removed)")
ax[0].set_title("Stopwatch and size (blue) vs tracking drill features (orange)", fontsize=10)
yrs = ["2023", "2024", "2025"]; g = [-.147, -.139, .122]; lo = [-.287, -.337, .017]; hi = [-.031, -.008, .279]
rg = [-.035, -.018, -.020]; rlo = [-.076, -.090, -.058]; rhi = [.024, .068, .033]
for i in range(3):
    ax[1].plot([lo[i], hi[i]], [i + .12, i + .12], color=BLUE, lw=2.2); ax[1].plot(g[i], i + .12, "o", color=BLUE)
    ax[1].plot([rlo[i], rhi[i]], [i - .12, i - .12], color=GREY, lw=2.2); ax[1].plot(rg[i], i - .12, "o", color=GREY)
ax[1].set_yticks(range(3)); ax[1].set_yticklabels(["Test class " + y for y in yrs]); ax[1].axvline(0, color="k", lw=.8)
ax[1].plot([], [], color=BLUE, lw=3, label="Pass rushers, get-off"); ax[1].plot([], [], color=GREY, lw=3, label="Receivers")
ax[1].legend(fontsize=8, frameon=False, loc="lower right")
ax[1].set_xlabel("Gain from tracking, trained on the other two classes")
ax[1].set_title("Leave-one-draft-class-out hold-out", fontsize=10)
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("docs/fig_main.png", dpi=130); plt.close()
