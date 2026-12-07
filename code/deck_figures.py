"""Slide-sized figures for the presentation, drawn at their printed size so font sizes are true points.

Design rules taken from the course (lectures 3b-3d, 6b): one colour per cluster everywhere, grey for
everything that is not a cluster, direct labels instead of legends, numbers printed on heatmaps,
distributions behind summaries, intervals where a value is uncertain, shared scales across small multiples.

Run after build_notebook.py and deck_data.py:  python deck_figures.py
Figures are written to outputs/deck/.
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

from deck_data import FEATURES, OUT as DATA, SEED, load

OUT = DATA
HERE_RAW = DATA.parent.parent / "../data"
OUT.mkdir(exist_ok=True)

raw, df, T, Z, lab, funnel, p99 = load()
D = pickle.load(open(DATA / "data.pkl", "rb"))

INK, MUTED, LINE = "#1F2933", "#5F6B7A", "#E4DCCD"
GREY, PALE = "#8C95A1", "#D5D9DE"
RED, TEAL, OCHRE, INDIGO = "#D9522C", "#12877F", "#B7791F", "#3F4FA3"
# a hue keeps its meaning across K: ochre = long stay, indigo = larger homes, red = large operators (K = 4 only)
CLUSTER = {3: [OCHRE, TEAL, INDIGO], 4: [OCHRE, TEAL, RED, INDIGO]}
NAMES = {3: ["C0 long stay", "C1 typical short stay", "C2 larger homes"],
         4: ["C0 long stay", "C1 small hosts", "C2 large operators", "C3 larger homes"]}
NICE = ["price", "guests", "bedrooms", "minimum\nnights", "days\navailable", "reviews\nper month", "host\nlistings"]
GREYS = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#3A4552"])
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "legend.frameon": False, "savefig.dpi": 220,
})
aspect = 1 / np.cos(np.radians(45.46))
rng = np.random.default_rng(SEED)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def new(w, h, *a, **k):
    return plt.subplots(*a, figsize=(w, h), layout="constrained", **k)


def bare(ax, keep=()):
    for s in ("left", "bottom", "top", "right"):
        if s not in keep:
            ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# ── title map ──
fig, ax = new(4.6, 4.6)
for c in [1, 2, 0]:
    m = lab[3] == c
    ax.scatter(df.longitude[m], df.latitude[m], s=2.2, color=CLUSTER[3][c], alpha=.7, label=NAMES[3][c], linewidths=0)
ax.plot(9.1919, 45.4641, "*", color=INK, ms=11)
ax.set_aspect(aspect); ax.axis("off")
ax.legend(loc="upper left", markerscale=4, fontsize=9, handletextpad=.2)
save(fig, "title_map")

# ── missing values ──
miss = raw.isna().mean().mul(100)
miss = miss[miss > 0].sort_values(ascending=False).head(18)
blocked = {"bathrooms", "host_response_rate", "host_acceptance_rate"}
miss = miss.reindex(sorted(miss.index, key=lambda c: (-miss[c], c not in blocked)))
fig, ax = new(8.0, 4.1)
y = np.arange(len(miss))[::-1]
ax.barh(y, miss.values, color=[RED if c in blocked else (GREY if miss[c] == 100 else PALE) for c in miss.index], height=.72)
ax.set_yticks(y, miss.index, fontsize=9)
for yi, v in zip(y, miss.values):
    ax.text(v + 1, yi, f"{v:.0f} %", va="center", fontsize=9, color=MUTED)
ax.set_xlim(0, 175); ax.set_xticks([]); bare(ax)
full = int((miss == 100).sum())
cut = len(miss) - full - .5
ax.axhline(cut, color=INK, lw=1, ls="--")
ax.text(174, cut + 2.6, f"above the line:\n{full} columns, 100 % missing", ha="right", fontsize=10, fontweight="semibold")
ax.text(174, cut - 2.6, f"below:\n{len(miss) - full} columns partly missing", ha="right", fontsize=10, color=MUTED)
ax.set_title("18 emptiest columns (red: wanted for the analysis, but empty)", fontsize=11)
save(fig, "missing")

# ── cleaning waterfall ──
fig, ax = new(8.0, 4.1)
steps = ["raw data", "no price\n(missing value)", "price above\n99th percentile", "missing feature\n(missing value)",
         "used for\nclustering"]
ax.bar(0, funnel[0], color=GREY); ax.bar(4, funnel[3], color=INK)
for i in range(1, 4):
    drop = funnel[i - 1] - funnel[i]
    style = dict(color="white", edgecolor=RED, hatch="////", lw=1.2) if i == 2 else dict(color=RED, edgecolor=RED)
    ax.bar(i, drop, bottom=funnel[i], **style)
    ax.text(i, funnel[i - 1] + 600, f"−{drop:,}", ha="center", color=RED, fontsize=12)
    ax.text(i, funnel[i] - 900, f"{funnel[i]:,}\nleft", ha="center", va="top", fontsize=11)
ax.text(0, funnel[0] + 600, f"{funnel[0]:,}", ha="center", fontsize=13, fontweight="semibold")
ax.text(4, funnel[3] + 600, f"{funnel[3]:,} ({funnel[3] / funnel[0]:.1%})", ha="center", fontsize=13, fontweight="semibold")
for i in range(4):
    lvl = funnel[i] if i < 3 else funnel[3]
    ax.plot([i + .4, i + .6], [lvl, lvl], color=MUTED, lw=.8)
ax.set_xticks(range(5), steps, fontsize=10); ax.set_ylim(0, 28500); ax.set_xlim(-.5, 4.6); ax.set_yticks([])
bare(ax, keep=("bottom",))
save(fig, "waterfall")

# ── exploration ──
fig, ax = new(8.0, 4.0, 1, 2)
ax[0].hist(df.price, bins=60, color=GREY)
ax[0].axvline(df.price.median(), color=INK, lw=2.4, ls="--")
ax[0].annotate(f"median €{df.price.median():.0f}", (df.price.median(), ax[0].get_ylim()[1] * .9),
               xytext=(8, 0), textcoords="offset points")
ax[0].set(title="Nightly price (€)", ylabel="listings")
ax[1].hist(np.log(df.price), bins=60, color=GREY)
ax[1].set(title="Natural log of price", xlabel="ln(€)", ylabel="listings")
ax[0].set_xlabel("€")
ax[1].text(.98, .93, "price  →  ln(price)", transform=ax[1].transAxes, ha="right", fontsize=11, fontweight="semibold",
           bbox=dict(boxstyle="round", fc="white", ec=LINE))
save(fig, "price")

counts = df.room_type.value_counts()
med = df.groupby("room_type").price.median().reindex(counts.index)
fig, ax = new(8.0, 4.0, 1, 2, sharey=True)
share_txt = [f"{v:,.0f}  ({v / len(df):.1%})" for v in counts.values[::-1]]
for a_, v, title, txt in [(ax[0], counts, "How many listings", share_txt),
                          (ax[1], med, "Median nightly price (€)", [f"€{x:.0f}" for x in med.values[::-1]])]:
    b = a_.barh(counts.index[::-1], v.values[::-1], color=[GREY] * 3 + [INK])
    a_.bar_label(b, labels=txt, padding=4)
    a_.set_title(title); a_.margins(x=.42 if a_ is ax[0] else .2); a_.set_xticks([]); bare(a_)
save(fig, "room")

fig, ax = new(8.0, 4.0)
hb = ax.hexbin(df.availability_365, np.log10(df.price), gridsize=(55, 28), cmap=GREYS, bins="log", mincnt=1)
ax.set_yticks(np.log10([25, 50, 100, 200, 400, 800]), ["25", "50", "100", "200", "400", "800"])
ax.set(xlabel="days available in the next 365 (not occupancy)", ylabel="nightly price, € (log scale)")
ax.axhline(np.log10(df.price.median()), color=RED, lw=1.4, ls="--")
ax.text(4, np.log10(df.price.median()) + .04, f"median €{df.price.median():.0f}", color=RED, fontsize=10,
        fontweight="semibold", bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
cb = fig.colorbar(hb, ax=ax, shrink=.8, pad=.01); cb.set_label("listings per cell"); cb.outline.set_visible(False)
save(fig, "avail")


def heat(ax, M, rows, cols, vmin=-1, vmax=1, size=10, text=None):
    ax.imshow(M, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
    bare(ax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, text[i][j] if text else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=size,
                    color="white" if abs(M[i, j]) > .55 * vmax else INK)


corr_cols = FEATURES + ["beds", "number_of_reviews"]
fig, ax = new(8.0, 4.0)
heat(ax, df[corr_cols].corr("spearman").to_numpy(),
     [n.replace("\n", " ") for n in NICE] + ["beds", "number of reviews"],
     ["price", "guests", "bedr.", "min n.", "avail.", "rev/m", "hosts", "beds", "n rev."], size=9)
ax.axhline(6.5, color=INK, lw=3); ax.axvline(6.5, color=INK, lw=3)
for ticks in (ax.get_xticklabels()[7:], ax.get_yticklabels()[7:]):
    for t in ticks:
        t.set_color(RED); t.set_fontweight("semibold")
ax.set_title("Seven kept  |  two excluded (red), below and right of the black lines", fontsize=11)
save(fig, "corr")

# ── transformation: before and after ──
fig, ax = new(11.9, 4.2, 2, 7)
for j, f in enumerate(FEATURES):
    for i, (series, col) in enumerate([(df[f], GREY), (pd.Series(Z[:, j]), INK)]):
        a_ = ax[i, j]
        discrete = f in ("accommodates", "bedrooms")
        bins = np.arange(series.min() - .5, series.max() + 1) if (discrete and i == 0) else 30
        a_.hist(series, bins=bins, color=col)
        a_.set_yticks([]); bare(a_, keep=("bottom",)); a_.tick_params(labelsize=8, length=2)
        a_.set_title(f"skew {series.skew():.1f}", fontsize=10, fontweight="normal", color=MUTED)
    ax[0, j].set_xlabel(NICE[j].replace("\n", " "), fontsize=10, color=INK, fontweight="semibold")
    ax[1, j].set_xlabel("z-score", fontsize=9)
ax[0, 0].set_ylabel("original", color=INK, fontsize=11)
ax[1, 0].set_ylabel("log + standardised", color=INK, fontsize=11)
save(fig, "transform")

# ── PCA ──
pca = PCA().fit(Z)
P = pca.transform(Z)
ev = pca.explained_variance_
null = np.array([PCA().fit(np.column_stack([rng.permutation(Z[:, j]) for j in range(7)])).explained_variance_
                 for _ in range(200)])
thr = np.percentile(null, 95, axis=0)
x = np.arange(1, 8)
fig, ax = new(8.0, 4.0, 1, 2)
ax[0].plot(x, ev, "o-", color=INK)
ax[0].plot(x, thr, "s--", color=RED, lw=2.4, ms=5)
ax[0].axvspan(.6, 3.5, color=LINE, alpha=.45, lw=0)
ax[0].text(2.05, .32, "retained", ha="center", fontweight="semibold")
ax[0].text(1.5, 2.0, "observed", color=INK); ax[0].text(4.7, 1.12, "random, 95th percentile", color=RED, fontsize=10)
ax[0].set(title="Scree plot: eigenvalues", xlabel="component")
cum = pca.explained_variance_ratio_.cumsum() * 100
ax[1].bar(x, pca.explained_variance_ratio_ * 100, color=[INK] * 3 + [PALE] * 4)
ax[1].plot(x, cum, "o-", color=GREY)
ax[1].annotate(f"{cum[2]:.1f} %", (x[2], cum[2]), xytext=(-42, 8), textcoords="offset points", fontsize=15,
               fontweight="semibold")
ax[1].annotate(f"{cum[4]:.1f} %", (x[4], cum[4]), xytext=(2, -15), textcoords="offset points")
ax[1].set(title="Variance explained: each and total (%)", xlabel="component", ylim=(0, 108))
save(fig, "pca")

short = ["price", "guests", "bedrooms", "min. nights", "days avail.", "reviews/month", "host listings"]
fig = plt.figure(figsize=(8.2, 4.1), layout="constrained")
gs = fig.add_gridspec(1, 4, width_ratios=[2.7, .62, .62, .62])
a0 = fig.add_subplot(gs[0])
a0.hexbin(P[:, 0], P[:, 1], gridsize=60, cmap=GREYS, bins="log", mincnt=1, alpha=.55)
nudge = {"price": (0, -.35), "guests": (.35, -.1), "bedrooms": (.2, .25), "host listings": (.35, -.35)}
for j, n in enumerate(short):
    vx, vy = pca.components_[0, j] * 5, pca.components_[1, j] * 5
    a0.annotate("", (vx, vy), (0, 0), arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    dx, dy = nudge.get(n, (0, 0))
    a0.text(vx * 1.17 + dx, vy * 1.17 + dy, n, ha="center", va="center", fontsize=9, color=INK,
            bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
a0.set(title="Biplot: listings and feature directions", xlabel="PC1", ylabel="PC2", xlim=(-4.6, 6), ylim=(-4, 5))
for i in range(3):
    a_ = fig.add_subplot(gs[i + 1])
    v = pca.components_[i]
    a_.barh(range(7), v, color=[INK if abs(q) >= .4 else PALE for q in v])
    a_.set_xlim(-.85, .85); a_.invert_yaxis(); a_.axvline(0, color=MUTED, lw=.8)
    a_.set_title(["PC1\nsize,\nprice", "PC2\nstay,\nreviews", "PC3\nhost\nscale"][i], fontsize=10); a_.set_xticks([]); bare(a_)
    a_.set_yticks(range(7), short if i == 0 else [""] * 7, fontsize=9)
save(fig, "biplot")

# ── choosing K ──
ks = list(range(2, 9))
fig, ax = new(8.0, 4.0, 1, 2)
ax[0].plot(ks, [D["wcss"][k] / 1000 for k in ks], "o-", color=INK)
ax[0].set(title="Elbow: WCSS (thousands)", xlabel="K")
ax[1].plot(ks, [D["sil"][k] for k in ks], "o-", color=INK)
ax[1].plot(3, D["sil"][3], "o", ms=17, color=RED)
ax[1].annotate(f"K = 3: {D['sil'][3]:.2f}", (3, D["sil"][3]), xytext=(14, -6), textcoords="offset points",
               fontsize=14, fontweight="semibold", color=RED)
ax[1].plot(4, D["sil"][4], "o", ms=14, mfc="white", mec=RED, mew=2.4)
ax[1].annotate(f"K = 4: {D['sil'][4]:.2f}\nsecond candidate", (4, D["sil"][4]), xytext=(12, 2), textcoords="offset points")
ax[1].set(title="Silhouette (sample of 5,000)", xlabel="K")
save(fig, "k")

fig, ax = new(11.9, 4.3, 1, 2, sharex=True)
for a_, k in zip(ax, (3, 4)):
    s, l = D["sil_samples"][k]
    y0 = 0
    for c in range(k):
        v = np.sort(s[l == c])
        a_.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=CLUSTER[k][c], lw=0)
        a_.text(-.66, y0 + len(v) / 2, NAMES[k][c], va="center", color=CLUSTER[k][c], fontweight="semibold", fontsize=10)
        neg = (v < 0).mean() * 100
        a_.text(.62, y0 + len(v) / 2, f"mean {v.mean():.2f} · {neg:.0f} % < 0", va="center", fontsize=9, color=MUTED)
        y0 += len(v) + 90
    a_.axvline(s.mean(), color=INK, ls="--", lw=2.2)
    a_.set_title(f"K = {k}: average {s.mean():.2f} (dashed)")
    a_.set(xlim=(-.68, 1.0), xlabel="silhouette of each listing"); a_.set_xticks([-.2, 0, .2, .4, .6]); a_.set_yticks([]); a_.invert_yaxis()
    bare(a_, keep=("bottom",))
save(fig, "silhouette")

# ── Ward against K-means ──
fig, ax = new(11.9, 4.1, 1, 3, width_ratios=[3, 4, 5])
for a_, k in zip(ax, (3, 4, 5)):
    tab, ari = D["ward"][k]
    r, c = linear_sum_assignment(-tab)
    share = tab[:, c] / tab.sum(1, keepdims=True) * 100
    a_.imshow(share, cmap=GREYS, vmin=0, vmax=100, aspect="auto")
    for i in range(k):
        for j in range(k):
            if share[i, j] >= .5:
                a_.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=11,
                        color="white" if share[i, j] > 55 else INK)
    a_.set_xticks(range(k), [f"W{j}" for j in range(k)]); a_.set_yticks(range(k), [f"C{i}" for i in range(k)])
    bare(a_); a_.set_title(f"K = {k}  ·  ARI {ari:.2f}", fontsize=19)
    if k in CLUSTER:
        for t, col in zip(a_.get_yticklabels(), CLUSTER[k]):
            t.set_color(col); t.set_fontweight("semibold")
    a_.set_xlabel("Ward cluster")
ax[0].set_ylabel("K-means cluster (rows sum to 100 %)")
save(fig, "ward")

# ── Mean-shift ──
fig, ax = new(8.2, 4.1)
rows = D["meanshift"]
ypos = [8.6, 7.6, 6.6, 5.6, 3.6, 2.6, 1.6, .6]
for y_, (n_pc, bw, sizes) in zip(ypos, rows):
    share = sizes / sizes.sum() * 100
    left = 0
    for i, v in enumerate(share):
        ax.barh(y_, v, left=left, height=.75, color=INK if i == 0 else (GREY if i % 2 else PALE), lw=0)
        left += v
    ax.text(1.5, y_, f"largest {share[0]:.1f} %", va="center", color="white", fontsize=10)
    ax.text(102, y_, f"{len(sizes)} clusters", va="center", fontsize=10, color=MUTED)
ax.set_yticks(ypos, [f"bandwidth {r[1]:.2f}" for r in rows], fontsize=10)
ax.text(0, 9.35, "3 principal components", fontweight="semibold")
ax.text(0, 4.35, "5 principal components", fontweight="semibold")
for top, bottom in [(8.95, 5.25), (3.95, .25)]:
    ax.annotate("", (122, bottom), (122, top), arrowprops=dict(arrowstyle="->", color=RED, lw=1.8), annotation_clip=False)
    ax.text(125, top - .2, "narrow:\nmany small\nclusters", fontsize=9, color=RED, va="top")
    ax.text(125, bottom + .2, "wide:\none dominant", fontsize=9, color=RED, va="bottom")
ax.set_xlim(0, 144); ax.set_ylim(0, 9.8); ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
bare(ax, keep=("bottom",)); ax.spines["bottom"].set_bounds(0, 100)
save(fig, "meanshift")

# ── centroid heatmaps: features ordered by how strongly they separate any cluster ──
medians = {k: df.groupby(lab[k])[FEATURES].median() for k in (3, 4)}
for k in (3, 4):
    zm = pd.DataFrame(Z, columns=FEATURES).groupby(lab[k]).mean()
    order = zm.abs().max().sort_values(ascending=False).index
    fmt = {"price": "€{:.0f}", "accommodates": "{:.0f}", "bedrooms": "{:.0f}", "minimum_nights": "{:.0f}",
           "availability_365": "{:.0f}", "reviews_per_month": "{:.2f}", "calculated_host_listings_count": "{:.0f}"}
    text = [[f"{zm.loc[c, f]:+.2f}\nmedian {fmt[f].format(medians[k].loc[c, f])}" for f in order] for c in range(k)]
    sizes = np.bincount(lab[k])
    fig, ax = new(11.9, 4.2)
    heat(ax, zm[order].to_numpy(),
         [f"{NAMES[k][c]}\n{sizes[c]:,} · {sizes[c] / len(df):.0%}" for c in range(k)],
         [NICE[FEATURES.index(f)] for f in order], vmin=-2.6, vmax=2.6, size=11, text=text)
    ax.xaxis.tick_top(); ax.tick_params(labelsize=11); ax.tick_params(axis="y", labelsize=13)
    for tick, c in zip(ax.get_yticklabels(), range(k)):
        tick.set_color(CLUSTER[k][c]); tick.set_fontweight("semibold")
    for i in range(1, k):
        ax.axhline(i - .5, color="white", lw=4)
    if k == 4:
        ax.add_patch(Rectangle((-.47, 1.54), len(FEATURES) - .06, .92, fill=False, ec=RED, lw=3.5, zorder=5))
    save(fig, f"heat_k{k}")

# ── what K = 4 changes: flow from K = 3 ──
tab = pd.crosstab(lab[3], lab[4]).to_numpy()
fig, ax = new(8.2, 4.1)
gap = 700
total = len(df) + gap * 3


def blocks(sizes):
    out, y_ = [], total - (gap * (4 - len(sizes))) / 2
    for s in sizes:
        out.append((y_ - s, y_)); y_ -= s + gap
    return out


L, R = blocks(tab.sum(1)), blocks(tab.sum(0))
ltop, rtop = [b[1] for b in L], [b[1] for b in R]
for i in range(3):
    for j in range(4):
        v = tab[i, j]
        a1, a0 = ltop[i], ltop[i] - v
        b1, b0 = rtop[j], rtop[j] - v
        ltop[i], rtop[j] = a0, b0
        if v < 20:
            continue
        verts = [(.07, a1), (.5, a1), (.5, b1), (.93, b1), (.93, b0), (.5, b0), (.5, a0), (.07, a0), (.07, a1)]
        codes = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.CLOSEPOLY]
        main = (i, j) == (1, 2)
        ax.add_patch(PathPatch(MPath(verts, codes), fc=RED if main else CLUSTER[3][i], alpha=.65 if main else .28, lw=0))
        if main:
            ax.text(.5, (a0 + a1 + b0 + b1) / 4, f"{v:,} listings", ha="center", va="center", fontsize=14,
                    fontweight="semibold", color="white")
        if (i, j) == (0, 0):
            ax.text(.5, (a0 + a1 + b0 + b1) / 4, f"{v:,} stay long stays", ha="center", va="center", fontsize=10,
                    fontweight="semibold")
for (side, blocks_, k, x0) in [("l", L, 3, 0), ("r", R, 4, .93)]:
    for c, (lo, hi) in enumerate(blocks_):
        ax.add_patch(Rectangle((x0, lo), .07, hi - lo, color=CLUSTER[k][c], lw=0))
        ax.text(-.015 if side == "l" else 1.015, (lo + hi) / 2, f"{NAMES[k][c]}\n{hi - lo:,.0f}",
                ha="right" if side == "l" else "left", va="center", fontsize=10, color=CLUSTER[k][c],
                fontweight="semibold")
ax.text(.035, total + 500, "K = 3", ha="center", fontweight="semibold")
ax.text(.965, total + 500, "K = 4", ha="center", fontweight="semibold")
ax.set_xlim(-.36, 1.36); ax.set_ylim(0, total + 1500); ax.axis("off")
save(fig, "flow")

# ── clusters in PCA space ──
fig, ax = new(11.9, 4.2, 1, 2, sharex=True, sharey=True)
pick = rng.permutation(len(df))[:7000]
for a_, k in zip(ax, (3, 4)):
    a_.scatter(P[pick, 0], P[pick, 1], c=np.array(CLUSTER[k])[lab[k][pick]], s=4, alpha=.45, linewidths=0)
    for c in range(k):
        cx, cy = np.median(P[lab[k] == c, :2], axis=0)
        a_.text(cx, cy, f"C{c}", ha="center", va="center", fontsize=17, fontweight="semibold", color="white",
                bbox=dict(boxstyle="circle", fc=CLUSTER[k][c], ec="white", lw=1.5))
    a_.set(title=f"K = {k}", xlabel="PC1: size (30.4 % of variance)", xlim=(-4.5, 7), ylim=(-3.5, 5.5))
ax[0].set_ylabel("PC2: stay pattern (19.7 %)")
save(fig, "pca_clusters")

# ── stability: every repetition ──
fig, ax = new(11.9, 4.2, 1, 2, sharey=True)
for a_, level, title in [(ax[0], "listing", "80 % of listings"), (ax[1], "host", "80 % of hosts")]:
    for i, k in enumerate((3, 4, 5)):
        v = D["stab"][(k, level)]
        col = INK if k == 3 else GREY
        a_.scatter(i + rng.uniform(-.22, .22, len(v)), v, s=14, color=col, alpha=.55, linewidths=0)
        a_.plot([i - .3, i + .3], [v.mean()] * 2, color=RED, lw=2)
        a_.text(i, 1.045, f"mean {v.mean():.3f}", ha="center", fontsize=14, color=RED if (k, level) == (4, "host") else col,
                fontweight="semibold")
    a_.set_xticks(range(3), ["K = 3", "K = 4", "K = 5"], fontsize=12); a_.set_title(title, pad=16)
    a_.set_ylim(.35, 1.09)
ax[0].set_ylabel("agreement with the full-data solution (ARI)")
ax[1].annotate("K = 4: some host samples\nfall to about 0.4", (1.2, .42), (1.55, .66), fontsize=11, color=RED, ha="left",
               arrowprops=dict(arrowstyle="->", color=RED))
save(fig, "stability")

# ── external effect sizes ──
names = ["Licence code", "Superhost", "Neighbourhood", "Room type"]
fig, ax = new(8.2, 4.1, 2, 1, height_ratios=[4, 1.25])
for a_, items, lim, title in [(ax[0], names, (0, .85), "Association with cluster: Cramér's V (0 none, 1 complete)"),
                              (ax[1], ["Distance to Duomo"], (0, .12), "Distance to the Duomo: epsilon-squared")]:
    for y_, n in enumerate(items[::-1]):
        v3, v4 = D["effects"][3][n], D["effects"][4][n]
        a_.plot([0, max(v3, v4)], [y_, y_], color=LINE, lw=1, zorder=0)
        a_.scatter(v3, y_, s=110, color=INK, zorder=3)
        a_.scatter(v4, y_, s=110, facecolor="white", edgecolor=RED, lw=2, zorder=2)
        f = "{:.2f}" if lim[1] > .5 else "{:.3f}"
        a_.text(max(v3, v4) + lim[1] * .025, y_, f"{f.format(v3)}  /  {f.format(v4)}", va="center", fontsize=10)
    a_.set_yticks(range(len(items)), items[::-1]); a_.set_xlim(*lim); a_.set_ylim(-.6, len(items) - .4)
    a_.set_title(title, fontsize=11, loc="left"); bare(a_, keep=("bottom",))
ax[0].axvspan(0, .3, color=LINE, alpha=.4, lw=0); ax[0].axvspan(.6, .85, color=RED, alpha=.08, lw=0)
ax[0].text(.29, 1.45, "weak", ha="right", color=MUTED, fontsize=12); ax[0].text(.61, 3, "strong", color=RED, fontsize=12)
ax[0].get_yticklabels()[-1].set_fontweight("semibold"); ax[0].get_yticklabels()[-1].set_color(RED)
ax[0].text(.84, 1.4, "● K = 3", ha="right", color=INK); ax[0].text(.84, .8, "○ K = 4", ha="right", color=RED)
save(fig, "effects")

# ── held-out variables by cluster, with intervals ──
fig, ax = new(11.9, 4.2, 1, 4, width_ratios=[1.9, 1, 1, 1.05])
for a_, (f, title) in zip(ax, [("licence", "Licence code shown (%)"), ("superhost", "Superhost (%)"),
                               ("entire", "Entire home (%)")]):
    for c in range(3):
        p, lo, hi = (q * 100 for q in D["shares"][(3, c, f)])
        big = f == "licence"
        a_.errorbar(c, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=17 if big else 9, color=CLUSTER[3][c], capsize=5, lw=2)
        a_.text(c + .17, p, f"{p:.0f} %" if big else f"{p:.0f}", va="center", fontsize=18 if big else 11)
    a_.set(title=title, ylim=(0, 108), xlim=(-.5, 2.8)); a_.set_xticks(range(3), ["C0", "C1", "C2"])
    if f == "licence":
        a_.set_title(title, fontsize=15, color=RED)
a_ = ax[3]
bp = a_.boxplot([df.km_duomo[lab[3] == c] for c in range(3)], notch=True, showfliers=False, patch_artist=True,
                widths=.6, medianprops=dict(color="white", lw=2))
for c, box in enumerate(bp["boxes"]):
    box.set(facecolor=CLUSTER[3][c], edgecolor=CLUSTER[3][c])
    a_.text(c + 1, df.km_duomo[lab[3] == c].median() + .25, f"{df.km_duomo[lab[3] == c].median():.1f}",
            ha="center", color="white", fontsize=10)
a_.set_title("Distance to Duomo (km)"); a_.set_xticks([1, 2, 3], ["C0", "C1", "C2"])
save(fig, "heldout")

# ── surrogate models ──
fig = plt.figure(figsize=(11.9, 4.2), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.25, 1.1])
models = ["Majority baseline", "Decision tree", "Logistic regression"]
a_ = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
for g, k in enumerate((3, 4)):
    base = D["confusion"][(k, "Majority baseline")]
    base_acc = np.trace(base) / base.sum()
    for i, m in enumerate(models):
        y_ = g * 4 + i
        v = D["surrogate"][(k, m)]
        a_.scatter(v, [y_] * len(v), s=22, color=GREY, alpha=.6, linewidths=0)
        a_.scatter(v.mean(), y_, s=110, marker="D", color=INK)
        a_.text(.525, y_, f"{v.mean():.2f}", va="center", fontsize=13, fontweight="semibold")
        cm = D["confusion"][(k, m)]
        acc = np.trace(cm) / cm.sum()
        b.barh(y_, acc, color=GREY if i == 0 else PALE, height=.7)
        b.text(acc + .015, y_, f"{acc:.2f}", va="center", fontsize=10)
    a_.plot([1 / k] * 2, [g * 4 - .5, g * 4 + 2.5], color=RED, ls="--", lw=2)
    a_.text(1 / k + .004, g * 4 - .75, f"chance {1 / k:.2f}", color=RED, fontsize=10)
a_.set_yticks([0, 1, 2, 4, 5, 6], [f"K = {k} · {m}" for k in (3, 4) for m in models], fontsize=10)
a_.set_xlim(.2, .56); a_.set_ylim(6.6, -1.2); a_.set_title("Balanced accuracy (main measure)", fontsize=13)
bare(a_, keep=("bottom",))
b.set_ylim(6.6, -1.2); b.set_xlim(0, .82); b.set_yticks([]); b.set_xticks([])
b.set_title("Plain accuracy (for reference)", fontsize=11, color=MUTED); bare(b)
c_ = fig.add_subplot(gs[2])
cm = D["confusion"][(3, "Logistic regression")]
share = cm / cm.sum(1, keepdims=True) * 100
c_.imshow(share, cmap=GREYS, vmin=0, vmax=100, aspect="auto")
for i in range(3):
    for j in range(3):
        c_.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=12,
                color="white" if share[i, j] > 55 else INK)
c_.set_xticks(range(3), ["C0", "C1", "C2"]); c_.set_yticks(range(3), ["C0", "C1", "C2"])
bare(c_); c_.set_title("K = 3 logistic: where listings go (%)", fontsize=11)
c_.set_xlabel("predicted"); c_.set_ylabel("true")
save(fig, "surrogate")

# ── K = 3 against K = 4: only measures of cluster quality, where higher is better ──
panels = [("Separation\n(silhouette)", D["sil"][3], D["sil"][4], "{:.2f}", .32),
          ("Agreement with Ward\n(ARI)", D["ward"][3][1], D["ward"][4][1], "{:.2f}", 1.12),
          ("Stability, hosts resampled\n(mean ARI)", D["stab"][(3, "host")].mean(), D["stab"][(4, "host")].mean(), "{:.3f}", 1.12)]
fig, ax = new(11.9, 2.5, 1, 3)
for a_, (title, v3, v4, f, hi) in zip(ax, panels):
    b = a_.bar(["K = 3", "K = 4"], [v3, v4], color=[INK, PALE], width=.62)
    a_.bar_label(b, labels=[f.format(v3), f.format(v4)], padding=2, fontsize=14, fontweight="semibold")
    a_.set(title=title, ylim=(0, hi)); a_.set_yticks([]); bare(a_, keep=("bottom",))
save(fig, "decide")

# ── distributions behind the medians ──
specs = [("price", "Price (€, log)", "log"), ("accommodates", "Guests", "linear"), ("bedrooms", "Bedrooms", "linear"),
         ("minimum_nights", "Minimum nights (log)", "log"), ("availability_365", "Days available", "linear"),
         ("reviews_per_month", "Reviews per month", "symlog"),
         ("calculated_host_listings_count", "Host listings (log)", "log")]
fig, ax = new(11.9, 4.4, 2, 4)
for a_, (f, title, scale) in zip(ax.flat, specs):
    for c in range(3):
        v = df[f][lab[3] == c].to_numpy(float)
        s = rng.choice(v, 700, replace=False)
        jy = rng.uniform(-.18, .18, len(s)) if f in ("accommodates", "bedrooms", "minimum_nights") else 0
        a_.scatter(c + 1 + rng.uniform(-.34, .34, len(s)), s + jy, s=3, color=CLUSTER[3][c], alpha=.22, linewidths=0)
        a_.boxplot(v, positions=[c + 1], notch=True, showfliers=False, widths=.5, manage_ticks=False,
                   medianprops=dict(color=CLUSTER[3][c], lw=3), boxprops=dict(color=INK),
                   whiskerprops=dict(color=INK), capprops=dict(color=INK))
    if scale == "log":
        a_.set_yscale("log")
        ticks = {"price": [30, 100, 300, 1000], "minimum_nights": [1, 3, 10, 30, 100, 300],
                 "calculated_host_listings_count": [1, 3, 10, 30, 100, 400]}[f]
        a_.set_yticks(ticks, [str(t) for t in ticks]); a_.minorticks_off()
    if scale == "symlog":
        a_.set_yscale("symlog", linthresh=1); a_.set_yticks([0, .5, 1, 3, 10], ["0", "0.5", "1", "3", "10"])
        a_.minorticks_off()
    if f == "accommodates":
        a_.set_ylim(0, 10)
    if f == "bedrooms":
        a_.set_ylim(-.5, 4.5)
    a_.set_title(title, fontsize=11); a_.set_xticks([1, 2, 3], ["C0", "C1", "C2"]); a_.set_xlim(.4, 3.6)
    a_.tick_params(labelsize=9)
a_ = ax.flat[7]
a_.axis("off")
for c in range(3):
    a_.text(.02, .82 - .17 * c, "●  " + NAMES[3][c], color=CLUSTER[3][c], fontsize=12, fontweight="semibold",
            transform=a_.transAxes)
a_.text(.02, .08, "box: quartiles, notch: median ± CI\ndots: 700 listings per cluster", fontsize=10, color=MUTED,
        transform=a_.transAxes)
save(fig, "boxes")

# ── map ──
fig, ax = new(11.9, 4.5, 1, 3)
for c, a_ in enumerate(ax):
    m = lab[3] == c
    a_.scatter(df.longitude, df.latitude, s=.6, color="#D9D6CF", linewidths=0)
    a_.scatter(df.longitude[m], df.latitude[m], s=1.2, color=CLUSTER[3][c], alpha=.6, linewidths=0)
    a_.plot(9.1919, 45.4641, "*", color=INK, ms=19, mec="white", mew=1.4)
    a_.set_title(f"{NAMES[3][c]}  ·  {m.mean():.0%}"); a_.set_aspect(aspect); a_.axis("off")
save(fig, "map_k3")
json.dump({"funnel": funnel, "p99": float(p99), "median_price": float(df.price.median())},
          open(OUT / "facts.json", "w"))
print("figures written to", OUT)

# ── title picture: listing density by neighbourhood ──
import geopandas as gpd
from matplotlib.colors import LogNorm

hoods = gpd.read_file(HERE_RAW / "neighbourhoods.geojson")
counts = df.neighbourhood_cleansed.value_counts()
assert counts.index.isin(hoods.neighbourhood).all(), "neighbourhood names do not match the boundaries"
area = hoods.to_crs(32632).area / 1e6
hoods["density"] = hoods.neighbourhood.map(counts).fillna(0) / area
fig, ax = new(5.2, 5.4)
hoods.plot(ax=ax, color="#EFEBE3", edgecolor="white", linewidth=.6)
scale = LogNorm(vmin=1, vmax=hoods.density.max())
shades = LinearSegmentedColormap.from_list("warm", ["#FBE3D6", "#EE9C78", "#D9522C", "#6E1F0E"])
hoods[hoods.density >= 1].plot(ax=ax, column="density", cmap=shades, norm=scale, edgecolor="white", linewidth=.6)
ax.plot(9.1919, 45.4641, "*", color="white", ms=17, mec=INK, mew=1)
ax.set_aspect(aspect); ax.axis("off")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=shades), ax=ax, orientation="horizontal", shrink=.7, pad=.01)
cb.set_ticks([1, 10, 100], labels=["1", "10", "100"]); cb.minorticks_off(); cb.outline.set_visible(False)
cb.set_label("listings per km² (star = Duomo)", fontsize=10)
save(fig, "title_density")
print("title picture written")
