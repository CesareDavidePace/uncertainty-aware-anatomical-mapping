"""Figures of the manuscript, from the server JSON files (outputs/uncertainty_eval/). Fig. 1 is a scheme without data."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle
from make_numbers import CL, CF, AU, ROOT, k0, w; import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures/"); INK, SEC, GRID = "#191919", "#666666", "#e4e4e4"; COL = dict(A="#257de0", B="#f47230", C="#00b894"); MK = dict(A="o", B="s", C="D")
os.makedirs(D, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": SEC, "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
def save(f, n): f.savefig(D + n + ".pdf", bbox_inches="tight"); f.savefig(D + n + ".png", dpi=170, bbox_inches="tight"); plt.close(f)
def dot(ax, d, y, s, filled=True, k=1): ax.plot([k * v for v in d["ci_95"]], [y, y], color=COL[s], lw=1.6, solid_capstyle="round", zorder=2); ax.plot(k * d["estimate"], y, MK[s], ms=5.5, mfc=COL[s] if filled else "white", mec=COL[s], mew=1.4, zorder=3)
# 1 scheme
n = 150; f, a = plt.subplots(2, 1, figsize=(6.3, 2.9), sharex=True)
for ax, st, t, h in ((a[0], [0, 60, n - 60], "Separate windows", 0), (a[1], [0, 41, 82, n - 60], "Overlapping windows with warm-up", k0)):
    done = 0
    for i, b in enumerate(st):
        use = max(done, b + h if (h and i) or h else b); use = max(done, h) if h else max(done, b); ax.add_patch(Rectangle((b, -i), w, .62, fc="#efefef", ec=SEC, lw=.5)); ax.add_patch(Rectangle((use, -i), b + w - use, .62, fc="#257de0", ec="none"))
        done = b + w
    ax.set_ylim(-len(st) + .7, 1.0); ax.set_yticks([.31 - i for i in range(len(st))]); ax.set_yticklabels([f"Window {i + 1}" for i in range(len(st))]); ax.set_title(t, loc="left", fontsize=8.5, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
for ax in a: ax.axvspan(0, k0, fc="none", ec=INK, hatch="////", lw=0, alpha=.55, zorder=4); ax.axvline(k0, color=INK, lw=.8, ls=(0, (3, 2)), zorder=5)
a[1].set_xlim(0, n); a[1].set_xlabel("Frame of the trial (illustrative trial of 150 frames)")
f.legend([Rectangle((0, 0), 1, 1, fc="#257de0"), Rectangle((0, 0), 1, 1, fc="#efefef", ec=SEC, lw=.5), Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="/////", lw=.5)], ["prediction taken", "prediction discarded", f"first {k0} frames, left out of the comparison"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.09)); f.tight_layout(); save(f, "fig_inference")
# 2 gains
f, ax = plt.subplots(1, 2, figsize=(6.3, 2.0), gridspec_kw=dict(width_ratios=[1.5, 1])); yy = dict(A=2, B=1, C=0)
for q in "ABC":
    z = CL["cells"][f"{q}|W"]["gain50 RR, u_t"]; dot(ax[0], z["global_selection"], yy[q] + .14, q); dot(ax[0], z["within_trial"], yy[q] - .14, q, False); dot(ax[1], z["global_minus_within"], yy[q], q)
ax[0].set_xlim(0, None); ax[0].set_xlabel("Error reduction at 50% coverage (mm)"); ax[1].set_xlabel("Global minus within trial (mm)"); ax[1].axvline(0, color=SEC, lw=.8); ax[1].set_xlim(-.4, None)
for x in ax: x.set_yticks([2, 1, 0]); x.set_yticklabels(["Series A", "Series B", "Series C"]); x.set_ylim(-.5, 2.5); x.grid(axis="x", color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(axis="y", length=0)
H = lambda fill: plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=SEC if fill else "white", mec=SEC, mew=1.4); f.legend([H(True), H(False)], ["one global ranking", "half of every trial"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.38, -.1)); f.tight_layout(); save(f, "fig_selection")
# 3 advantage
f, ax = plt.subplots(1, 2, figsize=(6.3, 2.1), sharey=True); M = CF["configs"]["HRNet__2-cameras"]
for q in "ABC":
    r, u = CL["across"][q]["RR: advantage of the ensemble"], AU["configs"]["HRNet__2-cameras"][q]["nause"]
    for x, d1, d2 in ((ax[0], r["S19"], r["W"]), (ax[1], u["S19"]["advantage"], u["W"]["advantage"])): dot(x, d1, yy[q] + .14, q, False); dot(x, d2, yy[q] - .14, q)
for x, t in zip(ax, ("Within-trial Spearman correlation", "Within-trial nAUSE")): x.axvline(0, color=SEC, lw=.8); x.set_title(t, loc="left", fontsize=8.5, color=INK); x.set_yticks([2, 1, 0]); x.set_yticklabels(["Series A", "Series B", "Series C"]); x.set_ylim(-.5, 2.5); x.grid(axis="x", color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(axis="y", length=0); x.set_xlabel("Advantage of the ensemble over MC dropout")
f.legend([H(False), H(True)], ["separate windows", "with warm-up"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.53, -.1)); f.tight_layout(); save(f, "fig_advantage")
# 4 nine configurations
C = list(CF["configs"]); LB = lambda c: c.replace("OpenPose_highAccuracy", "OpenPose high acc.").replace("OpenPose_default", "OpenPose default").replace("__", ", ").replace("-cameras", " cam."); f, ax = plt.subplots(1, 4, figsize=(7.0, 4.3), sharey=True)
for i, c in enumerate(C):
    for j, q in enumerate("ABC"):
        y = -i + .24 - .24 * j; T = CF["configs"][c]
        for x, d in zip(ax, (T[f"{q}|W"]["gain50_global_minus_within"], T[f"{q}|across"]["advantage_S19_minus_W"], AU["configs"][c][q]["nause"]["advantage_S19_minus_W"], T["shared"][q]["R1"]["shared_share_corrected"])): x.plot(d["ci_95"], [y, y], color=COL[q], lw=1.3, zorder=2); x.plot(d["estimate"], y, MK[q], ms=3.6, color=COL[q], zorder=3)
for x, t, l in zip(ax, ("Selection", "Inference, Spearman", "Inference, nAUSE", "Shared share"), ("Global minus within\n(mm)", "Change in advantage\nof the ensemble", "Change in advantage\nof the ensemble", "Fraction of the\nsquared error")):
    x.set_title(t, loc="left", fontsize=8.5, color=INK); x.set_xlabel(l); x.grid(axis="x", color=GRID, lw=.6); x.set_axisbelow(True); x.set_yticks([-i for i in range(len(C))]); x.set_yticklabels([LB(c) for c in C]); x.tick_params(axis="y", length=0); x.set_ylim(-len(C) + .45, .55)
    if t != "Shared share": x.axvline(0, color=SEC, lw=.8)
ax[3].set_xlim(.9, 1)
f.legend([plt.Line2D([], [], color=COL[q], marker=MK[q], ms=4) for q in "ABC"], ["Series A", "Series B", "Series C"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.55, -.05)); f.tight_layout(w_pad=.8); save(f, "fig_configurations")
