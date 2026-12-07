"""Writes and executes Milan_clustering.ipynb, which follows the written methodology section by section.

Run:  python build_notebook.py
"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Data visualisation and clustering of Airbnb listings in Milan
**Question.** Can Airbnb listings in Milan be grouped into distinct profiles based on property characteristics,
pricing, booking conditions and host behaviour?

Sections are numbered as in the written methodology.
""")

code("""
import warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, MeanShift, estimate_bandwidth
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import (silhouette_score, adjusted_rand_score, accuracy_score,
                             balanced_accuracy_score, f1_score)
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
RAW = Path("../data/listings.csv")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999", "#000000"]
pd.options.display.float_format = "{:.3f}".format

def save(name):
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("## 2. Dataset")
code("""
raw = pd.read_csv(RAW, low_memory=False)
print(raw.shape)
miss = raw.isna().mean().mul(100).sort_values(ascending=False)
display(raw.dtypes.astype(str).value_counts().rename("columns").to_frame())
display(miss[miss > 0].round(1).rename("% missing").to_frame().head(20))
display(raw.describe().T[["count", "mean", "50%", "min", "max"]])
""")

md("""
## 3. Cleaning
Price is text; it is converted to a number. Listings with no price, price <= 0 or price above the 99th percentile
are excluded. High prices are not necessarily errors: excluding them is a methodological choice.
`reviews_per_month` is set to 0 only where there are no reviews at all.
""")
code("""
df = raw.copy()
df["price"] = pd.to_numeric(df["price"].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
p99 = df.loc[df.price > 0, "price"].quantile(0.99)
df.loc[(df.reviews_per_month.isna()) & (df.number_of_reviews == 0), "reviews_per_month"] = 0

FEATURES = ["price", "accommodates", "bedrooms", "minimum_nights", "availability_365",
            "reviews_per_month", "calculated_host_listings_count"]
steps = [("raw", len(df))]
df = df[df.price.notna() & (df.price > 0)];  steps.append(("has a positive price", len(df)))
df = df[df.price <= p99];                    steps.append(("price <= 99th percentile", len(df)))
df = df.dropna(subset=FEATURES).reset_index(drop=True); steps.append(("complete clustering features", len(df)))
print(f"99th percentile of price: {p99:.2f}")
pd.DataFrame(steps, columns=["step", "listings"])
""")

md("## 4. Exploratory analysis")
code("""
df[FEATURES].describe(percentiles=[.05, .25, .5, .75, .95, .99]).T
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df.price, bins=60, ax=ax[0], color=PALETTE[0]); ax[0].set(title="Nightly price", xlabel="EUR")
sns.histplot(np.log(df.price), bins=60, ax=ax[1], color=PALETTE[0]); ax[1].set(title="Log nightly price", xlabel="ln(EUR)")
save("01_price_distribution")

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
counts = df.room_type.value_counts()
ax[0].barh(counts.index[::-1], counts.values[::-1], color=PALETTE[0]); ax[0].set_title("Listings by room type")
ax[0].bar_label(ax[0].containers[0], fmt="{:,.0f}", padding=3); ax[0].margins(x=.15)
med = df.groupby("room_type").price.median().reindex(counts.index)
ax[1].barh(med.index[::-1], med.values[::-1], color=PALETTE[0]); ax[1].set_title("Median nightly price (EUR)")
ax[1].bar_label(ax[1].containers[0], fmt="{:.0f}", padding=3); ax[1].margins(x=.15)
save("02_room_type")

s = df.sample(5000, random_state=SEED)
plt.figure(figsize=(9, 4.5))
plt.scatter(s.availability_365, s.price, s=6, alpha=.25, color=PALETTE[0]); plt.yscale("log")
plt.xlabel("Days available in next 365 (not occupancy)"); plt.ylabel("Price (EUR, log scale)")
plt.title("Price and availability (random sample of 5,000)")
save("03_price_availability")

corr_cols = FEATURES + ["beds", "number_of_reviews"]
corr = df[corr_cols].corr("spearman")
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True)
plt.title("Spearman correlation"); save("04_spearman")
""")

md("""
## 5-6. Features, transformation, standardisation
Natural log for price, log(1+x) for minimum nights, reviews per month and host listing count; then z-scores.
""")
code("""
T = df[FEATURES].astype(float).copy()
T["price"] = np.log(T["price"])
for c in ["minimum_nights", "reviews_per_month", "calculated_host_listings_count"]:
    T[c] = np.log1p(T[c])
Z = StandardScaler().fit_transform(T)
print(Z.shape)
display(pd.DataFrame({"skew before": df[FEATURES].skew(), "skew after": T.skew()}))
""")

md("## 7. PCA and parallel analysis")
code("""
pca = PCA().fit(Z)
ev = pca.explained_variance_
rng = np.random.default_rng(SEED)
null = np.array([PCA().fit(np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])).explained_variance_
                 for _ in range(200)])
thr = np.percentile(null, 95, axis=0)
n_keep = int(np.argmin(ev > thr)) if not (ev > thr).all() else len(ev)
pcs = [f"PC{i+1}" for i in range(len(ev))]
display(pd.DataFrame({"explained %": pca.explained_variance_ratio_*100,
                      "cumulative %": pca.explained_variance_ratio_.cumsum()*100,
                      "eigenvalue": ev, "random 95th pct": thr, "retain": ev > thr}, index=pcs))
print("Components retained by parallel analysis:", n_keep)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
x = np.arange(1, 8)
ax[0].plot(x, ev, "o-", label="observed", color=PALETTE[0]); ax[0].plot(x, thr, "s--", label="random, 95th pct", color=PALETTE[1])
ax[0].set(title="Scree plot", xlabel="component", ylabel="eigenvalue"); ax[0].legend()
ax[1].plot(x, pca.explained_variance_ratio_.cumsum()*100, "o-", color=PALETTE[0])
ax[1].set(title="Cumulative explained variance (%)", xlabel="component", ylim=(0, 105))
load = pd.DataFrame(pca.components_[:3].T, index=FEATURES, columns=pcs[:3])
sns.heatmap(load, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[2]); ax[2].set_title("Loadings")
save("05_pca")

P = pca.transform(Z)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, j in zip(ax, [1, 2]):
    a.scatter(P[:, 0], P[:, j], s=3, alpha=.15, color=PALETTE[0]); a.set(xlabel="PC1", ylabel=f"PC{j+1}")
save("06_pca_scatter")
""")

md("""
## 8. K-means, K = 2 to 8
The silhouette is estimated on one fixed random sample of 5,000 listings.
""")
code("""
sil_idx = np.random.default_rng(SEED).choice(len(Z), 5000, replace=False)
km, rows = {}, []
for k in range(2, 9):
    m = KMeans(k, n_init=20, random_state=SEED).fit(Z)
    km[k] = m.labels_
    sizes = np.bincount(m.labels_)
    rows.append((k, m.inertia_, silhouette_score(Z[sil_idx], m.labels_[sil_idx]),
                 sizes.min()/len(Z)*100, sizes.max()/len(Z)*100))
kt = pd.DataFrame(rows, columns=["k", "WCSS", "silhouette", "smallest %", "largest %"]).set_index("k")
display(kt)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(kt.index, kt.WCSS, "o-", color=PALETTE[0]); ax[0].set(title="Elbow", xlabel="K", ylabel="WCSS")
ax[1].plot(kt.index, kt.silhouette, "o-", color=PALETTE[0]); ax[1].set(title="Silhouette", xlabel="K")
save("07_k_selection")
""")

md("""
## 9. Connectivity-constrained Ward clustering
This is Ward linkage restricted to a 10-nearest-neighbour graph, not unrestricted hierarchical clustering.
""")
code("""
conn = kneighbors_graph(Z, 10, include_self=False)
ward = {k: AgglomerativeClustering(k, linkage="ward", connectivity=conn).fit_predict(Z) for k in [3, 4, 5]}
pd.DataFrame([(k, adjusted_rand_score(km[k], ward[k]), np.bincount(ward[k]).tolist()) for k in ward],
             columns=["k", "ARI K-means vs Ward", "Ward cluster sizes"]).set_index("k")
""")

md("""
## 10. Mean-shift on 3 and 5 principal components
Bandwidth is set from the data (`estimate_bandwidth`) at several quantiles.
""")
code("""
rows = []
for n_pc in [3, 5]:
    X = P[:, :n_pc]
    for q in [0.05, 0.1, 0.2, 0.3]:
        bw = estimate_bandwidth(X, quantile=q, n_samples=3000, random_state=SEED)
        lab = MeanShift(bandwidth=bw, bin_seeding=True, n_jobs=-1).fit_predict(X)
        sizes = np.bincount(lab)
        rows.append((n_pc, q, bw, len(sizes), sizes.max()/len(X)*100, int((sizes < 0.01*len(X)).sum())))
pd.DataFrame(rows, columns=["PCs", "quantile", "bandwidth", "clusters", "largest %", "clusters under 1%"])
""")

md("""
## 11. Cluster profiles for K = 3 and K = 4
Medians of the original, untransformed variables. Clusters are relabelled by median price (0 = cheapest) so the
numbering is reproducible.
""")
code("""
for k in km:
    order = df.price.groupby(km[k]).median().sort_values().index
    km[k] = pd.Series(km[k]).map({old: new for new, old in enumerate(order)}).to_numpy()

def profile(k):
    lab = pd.Series(km[k], name="cluster")
    t = df[FEATURES].groupby(lab).median()
    t.insert(0, "share %", lab.value_counts(normalize=True).sort_index()*100)
    t.insert(0, "listings", lab.value_counts().sort_index())
    return t

for k in [3, 4]:
    print(f"K = {k}"); display(profile(k))
pd.crosstab(pd.Series(km[3], name="K=3"), pd.Series(km[4], name="K=4"))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for a, k in zip(ax, [3, 4]):
    zm = pd.DataFrame(Z, columns=FEATURES).groupby(km[k]).mean()
    sns.heatmap(zm.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-2, vmax=2, ax=a)
    a.set(title=f"Mean z-score by cluster, K = {k}", xlabel="cluster")
save("08_profile_heatmaps")
""")

md("""
## 12. Validation
### 12.3 Stability: 80% subsamples of listings and of hosts, 100 repetitions each
""")
code("""
hosts = df.host_id.to_numpy(); uh = np.unique(hosts)
def stability(k, level, reps=100):
    rng = np.random.default_rng(SEED)
    out = []
    for r in range(reps):
        if level == "listing":
            idx = rng.choice(len(Z), int(.8*len(Z)), replace=False)
        else:
            idx = np.flatnonzero(np.isin(hosts, rng.choice(uh, int(.8*len(uh)), replace=False)))
        lab = KMeans(k, n_init=10, random_state=r).fit_predict(Z[idx])
        out.append(adjusted_rand_score(km[k][idx], lab))
    return np.array(out)

stab = pd.DataFrame([(k, lv, a.mean(), a.std(), np.percentile(a, 5), a.min())
                     for k in [3, 4, 5] for lv in ["listing", "host"] for a in [stability(k, lv)]],
                    columns=["k", "resampled unit", "mean ARI", "sd", "5th pct", "min"])
stab
""")

md("""
### 12.4 External validation on variables not used for clustering
Listings of one host are not independent, so the p-values are preliminary. Effect sizes lead.
""")
code("""
R = 6371.0
lat, lon = np.radians(df.latitude), np.radians(df.longitude)
lat0, lon0 = np.radians(45.4641), np.radians(9.1919)
a = np.sin((lat-lat0)/2)**2 + np.cos(lat0)*np.cos(lat)*np.sin((lon-lon0)/2)**2
df["km_duomo"] = 2*R*np.arcsin(np.sqrt(a))
df["superhost"] = df.host_is_superhost.map({"t": "yes", "f": "no"}).fillna("unknown")
# An Italian national identification code (CIN) starts with IT; free text such as "applied" does not count.
df["licence_code"] = np.where(df.license.fillna("").str.strip().str.upper().str.startswith("IT"), "code shown", "no code")

def cramers_v(a, b):
    tab = pd.crosstab(a, b)
    chi2, p, dof, expected = stats.chi2_contingency(tab)
    return np.sqrt(chi2 / (tab.values.sum()*(min(tab.shape)-1))), p, (expected < 5).mean()

rows = []
for k in [3, 4]:
    for v in ["room_type", "superhost", "neighbourhood_cleansed", "licence_code"]:
        V, p, low = cramers_v(km[k], df[v])
        rows.append((k, v, "Cramer's V", V, p, low*100))
    H, p = stats.kruskal(*[df.km_duomo[km[k] == c] for c in range(k)])
    rows.append((k, "km_duomo", "epsilon-squared", H/(len(df)-1), p, np.nan))
ext = pd.DataFrame(rows, columns=["k", "variable", "effect", "value", "p (unadjusted for hosts)", "% cells expected < 5"])
display(ext)
for k in [3, 4]:
    print(f"K = {k}")
    display(pd.crosstab(km[k], df.room_type, normalize="index")*100)
    display(pd.DataFrame({"superhost %": (df.superhost == "yes").groupby(km[k]).mean()*100,
                          "licence code %": (df.licence_code == "code shown").groupby(km[k]).mean()*100,
                          "median km to Duomo": df.km_duomo.groupby(km[k]).median()}))
""")

md("""
## 13. Surrogate models
Predict the K-means label from external variables only. Five folds, stratified by cluster and grouped by host.
Rare neighbourhoods are pooled inside each training fold (`min_frequency`).
Both models use balanced class weights: without them they mostly predict the largest cluster. This raises balanced
accuracy and lowers plain accuracy, so both are reported.
""")
code("""
X = df[["superhost", "room_type", "km_duomo", "neighbourhood_cleansed"]]
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
                           ["superhost", "room_type", "neighbourhood_cleansed"]),
                          ("num", StandardScaler(), ["km_duomo"])])
models = {"majority baseline": DummyClassifier(strategy="most_frequent"),
          "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, class_weight="balanced", random_state=SEED),
          "multinomial logistic": LogisticRegression(max_iter=3000, class_weight="balanced")}
rows = []
for k in [3, 4]:
    y = km[k]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, hosts))
    assert all(len(np.unique(y[te])) == k for _, te in folds), "a fold is missing a cluster"
    for name, mod in models.items():
        s = []
        for tr, te in folds:
            pred = make_pipeline(prep, mod).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            s.append((accuracy_score(y[te], pred), balanced_accuracy_score(y[te], pred),
                      f1_score(y[te], pred, average="macro", zero_division=0)))
        rows.append((k, name, *np.mean(s, axis=0)))
sur = pd.DataFrame(rows, columns=["k", "model", "accuracy", "balanced accuracy", "macro F1"])
sur
""")
code("""
for k in [3, 4]:
    pipe = make_pipeline(prep, DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, class_weight="balanced", random_state=SEED)).fit(X, km[k])
    names = [n.split("__")[1] for n in pipe[0].get_feature_names_out()]
    print(f"=== Decision tree rules, K = {k} (km_duomo is standardised) ===")
    print(export_text(pipe[-1], feature_names=names))
for k in [3, 4]:
    pipe = make_pipeline(prep, LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X, km[k])
    names = [n.split("__")[1] for n in pipe[0].get_feature_names_out()]
    coef = pd.DataFrame(pipe[-1].coef_.T, index=names)
    print(f"K = {k}: largest logistic coefficients (association only)")
    display(coef.loc[coef.abs().max(axis=1).sort_values(ascending=False).head(10).index])
""")

md("## 14. K = 3 against K = 4")
code("""
side = {}
for k in [3, 4]:
    s = stab[stab.k == k].set_index("resampled unit")
    e = ext[ext.k == k].set_index("variable").value
    m = sur[sur.k == k].set_index("model")["balanced accuracy"]
    side[f"K = {k}"] = {"silhouette": kt.silhouette[k], "WCSS": kt.WCSS[k], "smallest cluster %": kt["smallest %"][k],
        "ARI with Ward": adjusted_rand_score(km[k], ward[k]),
        "stability, listings (mean ARI)": s.loc["listing", "mean ARI"], "stability, hosts (mean ARI)": s.loc["host", "mean ARI"],
        "room type, V": e["room_type"], "superhost, V": e["superhost"], "neighbourhood, V": e["neighbourhood_cleansed"],
        "distance, epsilon-sq": e["km_duomo"],
        "best surrogate balanced acc.": m.drop("majority baseline").max(), "chance (balanced acc.)": 1/k}
side = pd.DataFrame(side); side.to_csv(OUT / "k3_vs_k4.csv"); side
""")

md("""
## 15. Final visualisations
Drawn for both candidates so that the final choice of K stays open until the table above is judged.
Numbers on the bars are the values; cluster 0 is the cheapest.
""")
code("""
for k in [3, 4]:
    lab = km[k]; prof = profile(k); names = [f"C{c}" for c in range(k)]
    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    panels = [("Listings", prof.listings, "{:,.0f}"), ("Median price (EUR)", prof.price, "{:.0f}"),
              ("Median guest capacity", prof.accommodates, "{:.0f}"), ("Median minimum nights", prof.minimum_nights, "{:.0f}"),
              ("Median days available", prof.availability_365, "{:.0f}"),
              ("Superhost %", pd.Series(df.superhost == "yes").groupby(lab).mean()*100, "{:.0f}"),
              ("Median km to Duomo", df.km_duomo.groupby(lab).median(), "{:.1f}")]
    for a, (title, v, f) in zip(ax.flat, panels):
        b = a.bar(names, v.values, color=PALETTE[:k]); a.bar_label(b, fmt=f); a.set_title(title); a.margins(y=.12)
    comp = pd.crosstab(lab, df.room_type, normalize="index")*100
    comp.index = names
    comp.plot.bar(stacked=True, ax=ax.flat[7], color=PALETTE[:comp.shape[1]], rot=0, legend=True)
    ax.flat[7].set_title("Room type (%)"); ax.flat[7].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Cluster profiles, K = {k}", fontsize=14)
    save(f"09_profiles_k{k}")

    # One panel per cluster: overlapping colours on a single map hide the smaller groups.
    fig, ax = plt.subplots(1, k, figsize=(4.6*k, 5), sharex=True, sharey=True)
    for c, a in enumerate(ax):
        a.scatter(df.longitude, df.latitude, s=1, color="#dddddd")
        a.scatter(df.longitude[lab == c], df.latitude[lab == c], s=1.5, alpha=.5, color=PALETTE[c])
        a.plot(9.1919, 45.4641, "k*", ms=10)
        a.set_title(f"C{c} ({(lab == c).mean():.0%})"); a.set_aspect(1/np.cos(np.radians(45.46))); a.grid(False)
    fig.suptitle(f"Where each cluster is, K = {k} (star = Duomo)", fontsize=14)
    save(f"10_map_k{k}")

df[["id", "host_id"]].assign(cluster_k3=km[3], cluster_k4=km[4]).to_csv(OUT / "cluster_labels.csv", index=False)
""")

md("""
## 16. Limitations
1. **One snapshot.** Inside Airbnb scrape of September 2026; prices and availability change.
2. **Price is not comparable across stay lengths.** All listings are kept. Listings with a minimum of 30+ nights are typically priced from a 31-night quote and the others from a 1-night quote, so part of the long-stay group's lower price reflects how it was quoted.
3. **Price filter.** The top 1% (above EUR 1,107) is excluded, including legitimate luxury listings.
4. **Missing information.** Some potentially useful variables are empty.
5. **K-means assumptions.** It favours compact, roughly spherical groups under Euclidean distance.
6. **Host dependence.** One host can own many listings, so the unadjusted p-values are preliminary.
7. **Associations only.** External differences are not causal.
8. **Surrogate models.** They use a few external variables and beat chance only modestly (balanced accuracy about 0.46 for K = 3 against 0.33), with low plain accuracy, so they do not reliably predict a listing's cluster.
9. **Distance** to the Duomo is a straight line, not travel time.

## 19. Conclusion
K = 3 is the recommended solution: it has the higher silhouette (0.26 against 0.21 for K = 4), closer agreement with Ward (ARI 0.92 against 0.64) and better stability when hosts are resampled (0.996 against 0.83). K = 4 separates superhost status and distance more clearly.

| Profile | Share | Median price (EUR) | Median guests | Median minimum nights | Superhost | Licence code shown |
|---|---|---|---|---|---|---|
| C0: long stay | 12% | 89 | 2 | 31 | 12% | 14% |
| C1: typical short stay | 68% | 155 | 3 | 1 | 34% | 95% |
| C2: larger homes | 20% | 250 | 5 | 1 | 36% | 94% |

These are descriptive profiles, not natural market types. Room type, superhost status and location differ only weakly between them.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
target = HERE / "Milan_clustering.ipynb"
try:
    NotebookClient(nb, timeout=3600, resources={"metadata": {"path": str(HERE)}}).execute()
finally:
    nbf.write(nb, target)

# Plain-text copy of every output, for checking the numbers
log = []
for i, c in enumerate(nb.cells):
    for o in c.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain", "")
        log.append(f"--- cell {i}\n{t}")
(HERE / "outputs" / "results.txt").write_text("\n".join(log), encoding="utf-8")
print("done:", target)
