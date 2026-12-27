# Draws the summary figure from numbers printed by the Kaggle notebook run (analysis_v2, sha256 7e33fadf...).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
n = ["Stopwatch\n+ size + draft", "Tracking\nonly", "Both"]; v = [0.477, 0.380, 0.472]
ax[0].bar(n, v, color=["#4C78A8", "#F58518", "#54A24B"]); ax[0].set_ylim(0, 0.6)
for i, x in enumerate(v): ax[0].text(i, x + .01, "%.2f" % x, ha="center")
ax[0].set_ylabel("Cross-validated R$^2$"); ax[0].set_title("Predicting get-off (n=103)\ngain from tracking -0.005, 95% [-0.062, 0.059]", fontsize=10)
f = [("Weight", .525, .377, .662), ("10-yd split", .392, .186, .573), ("Broad jump", -.365, -.542, -.127), ("40 time", .361, .13, .539),
     ("Run-the-hoop d2", -.304, -.469, -.132), ("Four-bag s2", -.248, -.403, -.089), ("Vertical", -.221, -.424, -.024)][::-1]
for i, (a, r, lo, hi) in enumerate(f):
    ax[1].plot([lo, hi], [i, i], color="#4C78A8", lw=2); ax[1].plot(r, i, "o", color="#1f3b5c")
ax[1].set_yticks(range(len(f))); ax[1].set_yticklabels([x[0] for x in f]); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_xlabel("Rank correlation with get-off (position removed)"); ax[1].set_title("Single features, 95% bootstrap interval", fontsize=10)
m = ["Stopwatch\n+ size + draft", "+ tracking"]; g = [.1663, .1585]; lo = [.1283, .1178]; hi = [.2026, .1972]
ax[2].bar(m, g, color=["#4C78A8", "#54A24B"], yerr=[[a - b for a, b in zip(g, lo)], [b - a for a, b in zip(g, hi)]], capsize=6)
ax[2].set_ylabel("Actual get-off gap (s)"); ax[2].set_title("Predicted-slowest minus predicted-fastest quarter", fontsize=10)
plt.tight_layout(); plt.savefig("docs/fig_summary.png", dpi=110)
