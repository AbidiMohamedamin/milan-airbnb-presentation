"""Values behind the presentation figures that the notebook only reports as summaries.

Same data, seeds and settings as build_notebook.py, so the summaries match. Writes outputs/deck/data.pkl.
Run after build_notebook.py:  python deck_data.py   (a few minutes)
"""
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans, MeanShift, estimate_bandwidth
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix, silhouette_samples
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import kneighbors_graph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)
HERE = Path(__file__).resolve().parent
RAW = HERE / "../data/listings.csv"
OUT = HERE / "outputs" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
FEATURES = ["price", "accommodates", "bedrooms", "minimum_nights", "availability_365",
            "reviews_per_month", "calculated_host_listings_count"]


def load():
    """Cleaned data, transformed features, z-scores and the notebook's cluster labels."""
    raw = pd.read_csv(RAW, low_memory=False)
    df = raw.copy()
    df["price"] = pd.to_numeric(df["price"].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
    p99 = df.loc[df.price > 0, "price"].quantile(0.99)
    df.loc[df.reviews_per_month.isna() & (df.number_of_reviews == 0), "reviews_per_month"] = 0
    funnel = [len(df)]
    df = df[df.price.notna() & (df.price > 0)]; funnel.append(len(df))
    df = df[df.price <= p99]; funnel.append(len(df))
    df = df.dropna(subset=FEATURES).reset_index(drop=True); funnel.append(len(df))
    labels = pd.read_csv(HERE / "outputs" / "cluster_labels.csv")
    assert (labels.id.to_numpy() == df.id.to_numpy()).all(), "cluster labels do not line up with the cleaned data"
    lab = {3: labels.cluster_k3.to_numpy(), 4: labels.cluster_k4.to_numpy()}

    T = df[FEATURES].astype(float).copy()
    T["price"] = np.log(T["price"])
    for c in ["minimum_nights", "reviews_per_month", "calculated_host_listings_count"]:
        T[c] = np.log1p(T[c])
    Z = StandardScaler().fit_transform(T)

    lat, lon = np.radians(df.latitude), np.radians(df.longitude)
    lat0, lon0 = np.radians(45.4641), np.radians(9.1919)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    df["km_duomo"] = 2 * 6371 * np.arcsin(np.sqrt(a))
    df["superhost"] = df.host_is_superhost.map({"t": "yes", "f": "no"}).fillna("unknown")
    df["licence"] = df.license.fillna("").str.strip().str.upper().str.startswith("IT")
    return raw, df, T, Z, lab, funnel, p99


def main():
    raw, df, T, Z, lab, funnel, p99 = load()
    out = {"funnel": funnel, "p99": float(p99)}
    hosts = df.host_id.to_numpy()
    uh = np.unique(hosts)

    # choosing K
    sil_idx = np.random.default_rng(SEED).choice(len(Z), 5000, replace=False)
    out["wcss"], out["sil"] = {}, {}
    for k in range(2, 9):
        m = KMeans(k, n_init=20, random_state=SEED).fit(Z)
        s = silhouette_samples(Z[sil_idx], m.labels_[sil_idx])
        out["wcss"][k], out["sil"][k] = float(m.inertia_), float(s.mean())
    out["sil_samples"] = {k: (silhouette_samples(Z[sil_idx], lab[k][sil_idx]), lab[k][sil_idx]) for k in (3, 4)}
    print("K done", flush=True)

    # Ward
    conn = kneighbors_graph(Z, 10, include_self=False)
    out["ward"] = {}
    for k in (3, 4, 5):
        w = AgglomerativeClustering(k, linkage="ward", connectivity=conn).fit_predict(Z)
        km = lab[k] if k in lab else KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)
        out["ward"][k] = (pd.crosstab(km, w).to_numpy(), adjusted_rand_score(km, w))
    print("Ward done", flush=True)

    # Mean-shift
    P = PCA().fit_transform(Z)
    out["meanshift"] = []
    for n_pc in (3, 5):
        X = P[:, :n_pc]
        for q in (0.05, 0.1, 0.2, 0.3):
            bw = estimate_bandwidth(X, quantile=q, n_samples=3000, random_state=SEED)
            m = MeanShift(bandwidth=bw, bin_seeding=True, n_jobs=-1).fit_predict(X)
            out["meanshift"].append((n_pc, float(bw), np.sort(np.bincount(m))[::-1]))
    print("Mean-shift done", flush=True)

    # stability: every repetition, not only the summary
    out["stab"] = {}
    for k in (3, 4, 5):
        ref = lab[k] if k in lab else KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)
        for level in ("listing", "host"):
            rng = np.random.default_rng(SEED)
            vals = []
            for r in range(100):
                if level == "listing":
                    idx = rng.choice(len(Z), int(.8 * len(Z)), replace=False)
                else:
                    idx = np.flatnonzero(np.isin(hosts, rng.choice(uh, int(.8 * len(uh)), replace=False)))
                m = KMeans(k, n_init=10, random_state=r).fit_predict(Z[idx])
                vals.append(adjusted_rand_score(ref[idx], m))
            out["stab"][(k, level)] = np.array(vals)
            print("stability", k, level, round(float(np.mean(vals)), 3), flush=True)

    # external effect sizes
    out["effects"] = {}
    for k in (3, 4):
        eff = {}
        for name, col in [("Room type", df.room_type), ("Superhost", df.superhost),
                          ("Neighbourhood", df.neighbourhood_cleansed), ("Licence code", df.licence)]:
            tab = pd.crosstab(lab[k], col)
            chi2 = stats.chi2_contingency(tab)[0]
            eff[name] = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))
        H = stats.kruskal(*[df.km_duomo[lab[k] == c] for c in range(k)])[0]
        eff["Distance to Duomo"] = float(H / (len(df) - 1))
        out["effects"][k] = eff

    # shares per cluster with 95 % intervals from resampling hosts, not listings
    flags = pd.DataFrame({"superhost": df.superhost == "yes", "entire": df.room_type == "Entire home/apt",
                          "licence": df.licence}).astype(float)
    code = pd.factorize(hosts)[0]
    nh = code.max() + 1
    rng = np.random.default_rng(SEED)
    out["shares"] = {}
    for k in (3, 4):
        for c in range(k):
            m = (lab[k] == c).astype(float)
            den = np.bincount(code, weights=m, minlength=nh)
            for f in flags:
                num = np.bincount(code, weights=m * flags[f].to_numpy(), minlength=nh)
                boot = []
                for _ in range(1000):
                    w = np.bincount(rng.integers(0, nh, nh), minlength=nh)
                    boot.append((w @ num) / (w @ den))
                out["shares"][(k, c, f)] = (num.sum() / den.sum(), *np.percentile(boot, [2.5, 97.5]))
    print("intervals done", flush=True)

    # surrogate models: per-fold scores and pooled out-of-fold confusion matrix
    X = df[["superhost", "room_type", "km_duomo", "neighbourhood_cleansed"]]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
                               ["superhost", "room_type", "neighbourhood_cleansed"]),
                              ("num", StandardScaler(), ["km_duomo"])])
    models = {"Majority baseline": DummyClassifier(strategy="most_frequent"),
              "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, class_weight="balanced", random_state=SEED),
              "Logistic regression": LogisticRegression(max_iter=3000, class_weight="balanced")}
    out["surrogate"], out["confusion"] = {}, {}
    for k in (3, 4):
        y = lab[k]
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, hosts))
        for name, mod in models.items():
            scores, cm = [], np.zeros((k, k))
            for tr, te in folds:
                pred = make_pipeline(prep, mod).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
                scores.append(balanced_accuracy_score(y[te], pred))
                cm += confusion_matrix(y[te], pred, labels=range(k))
            out["surrogate"][(k, name)] = np.array(scores)
            out["confusion"][(k, name)] = cm

    pickle.dump(out, open(OUT / "data.pkl", "wb"))
    print("saved")


if __name__ == "__main__":
    main()
