"""Experiment: K-means on principal components instead of the seven standardised features.

Run after build_notebook.py:  python pca_experiment.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 42
FEATURES = ["price", "accommodates", "bedrooms", "minimum_nights", "availability_365",
            "reviews_per_month", "calculated_host_listings_count"]

# cleaned exactly as in the notebook
df = pd.read_csv(HERE / "../data/listings.csv", low_memory=False)
df["price"] = pd.to_numeric(df["price"].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
p99 = df.loc[df.price > 0, "price"].quantile(0.99)
df.loc[df.reviews_per_month.isna() & (df.number_of_reviews == 0), "reviews_per_month"] = 0
df = df[df.price.notna() & (df.price > 0) & (df.price <= p99)].dropna(subset=FEATURES).reset_index(drop=True)

labels = pd.read_csv(HERE / "outputs" / "cluster_labels.csv")
assert (labels.id.to_numpy() == df.id.to_numpy()).all(), "cluster labels do not line up with the cleaned data"
lab = {3: labels.cluster_k3.to_numpy(), 4: labels.cluster_k4.to_numpy()}

T = df[FEATURES].astype(float).copy()
T["price"] = np.log(T["price"])
for c in ["minimum_nights", "reviews_per_month", "calculated_host_listings_count"]:
    T[c] = np.log1p(T[c])
Z = StandardScaler().fit_transform(T)
P = PCA().fit_transform(Z)
hosts = df.host_id.to_numpy()
uh = np.unique(hosts)
sil_idx = np.random.default_rng(SEED).choice(len(Z), 5000, replace=False)
spaces = {"7 features": Z, "2 PCs": P[:, :2], "3 PCs": P[:, :3], "5 PCs": P[:, :5]}

rows, profiles = [], {}
for name, X in spaces.items():
    for k in (3, 4):
        m = KMeans(k, n_init=20, random_state=SEED).fit(X)
        # number clusters by median price, as the notebook does
        order = df.price.groupby(m.labels_).median().sort_values().index
        l = pd.Series(m.labels_).map({old: new for new, old in enumerate(order)}).to_numpy()
        rng = np.random.default_rng(SEED)
        stab = []
        for r in range(100):
            idx = np.flatnonzero(np.isin(hosts, rng.choice(uh, int(.8 * len(uh)), replace=False)))
            stab.append(adjusted_rand_score(l[idx], KMeans(k, n_init=10, random_state=r).fit_predict(X[idx])))
        rows.append((name, k, silhouette_score(X[sil_idx], l[sil_idx]), silhouette_score(Z[sil_idx], l[sil_idx]),
                     adjusted_rand_score(lab[k], l), (lab[k] == l).mean() * 100, np.mean(stab), np.min(stab)))
        t = df[FEATURES].groupby(l).median()
        t.insert(0, "share %", np.bincount(l) / len(l) * 100)
        profiles[(name, k)] = t
        print("done", name, k, flush=True)

res = pd.DataFrame(rows, columns=["space", "k", "silhouette (own space)", "silhouette (7 features)",
                                  "ARI with 7-feature labels", "same cluster %", "host stability", "worst resample"])
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))
for key, t in profiles.items():
    print("\n", key)
    print(t.round(2).to_string())
