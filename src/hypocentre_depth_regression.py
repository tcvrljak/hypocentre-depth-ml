import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import stats

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, pairwise_distances
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# settings

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "earthquakes_2000_2025.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEEDS = [42, 13, 72, 203, 452]
N_SPLITS = 5
BLOCK_DEG = 1.0
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = 12, 20, 40, 47

dark, gray = "#191919", "#666666"
blues = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
cv_names = {"random": "Random CV", "spatial": "Spatial block CV"}

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.edgecolor": gray, "axes.labelcolor": dark,
    "xtick.color": gray, "ytick.color": gray,
    "text.color": dark, "pdf.fonttype": 42,
})


# data

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)
if "type" in df.columns:
    df = df[df["type"] == "earthquake"].copy()

df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
df["year"] = df["time"].dt.year
month = df["time"].dt.month
df["month_sin"] = np.sin(2 * np.pi * month / 12)
df["month_cos"] = np.cos(2 * np.pi * month / 12)

features = ["latitude", "longitude", "mag", "year", "month_sin", "month_cos"]
data = df[features + ["depth"]].dropna()
data = data[data["depth"] >= 0].reset_index(drop=True)
X, y = data[features], data["depth"]
N = len(data)

lat = np.floor(data["latitude"] / BLOCK_DEG).astype(int)
lon = np.floor(data["longitude"] / BLOCK_DEG).astype(int)
block = lat.astype(str) + "_" + lon.astype(str)

print(f"Events: {N}, blocks: {block.nunique()}")


# random and 1° block folds

def spatial_folds(block, n_splits, seed):
    rng = np.random.default_rng(seed)
    counts = block.value_counts()
    fold_of, size = {}, np.zeros(n_splits)
    for b in rng.permutation(counts.index.values):
        f = int(np.argmin(size))
        fold_of[b] = f
        size[f] += counts[b]
    fold = block.map(fold_of).values
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_splits)]


splits = {"random": [], "spatial": []}
for rep, seed in enumerate(SEEDS, 1):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(kf.split(X), 1):
        splits["random"].append((rep, seed, fold, tr, te))
    for fold, (tr, te) in enumerate(spatial_folds(block, N_SPLITS, seed), 1):
        splits["spatial"].append((rep, seed, fold, tr, te))


# models

class RBFNNRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, n_centers=50, alpha=1.0, random_state=42):
        self.n_centers = n_centers
        self.alpha = alpha
        self.random_state = random_state

    def _rbf(self, X):
        return np.exp(-self.gamma_ * pairwise_distances(X, self.centers_) ** 2)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        km = KMeans(n_clusters=self.n_centers, random_state=self.random_state, n_init=10)
        self.centers_ = km.fit(X).cluster_centers_
        d = pairwise_distances(self.centers_)
        self.gamma_ = 1.0 / (2.0 * np.median(d[d > 0]) ** 2)
        self.ridge_ = Ridge(alpha=self.alpha).fit(self._rbf(X), y)
        return self

    def predict(self, X):
        return self.ridge_.predict(self._rbf(np.asarray(X)))


def scaled(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


models = {
    "Dummy baseline (mean)": DummyRegressor(strategy="mean"),
    "Linear regression": scaled(LinearRegression()),
    "RBF neural network": scaled(RBFNNRegressor(n_centers=50, alpha=1.0, random_state=42)),
    "MLP neural network": scaled(MLPRegressor(
        hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
        alpha=0.0001, learning_rate_init=0.001, max_iter=1000,
        early_stopping=True, validation_fraction=0.2, n_iter_no_change=20,
        random_state=42)),
}
names = list(models)


# run CV

rows, oof = [], {}
for scheme, folds in splits.items():
    for name, model in models.items():
        for rep, seed, fold, tr, te in folds:
            pred = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
            mse = mean_squared_error(y.iloc[te], pred)
            rows.append({"scheme": scheme, "model": name, "repeat": rep,
                         "seed": seed, "fold": fold, "n_test": len(te),
                         "MAE": mean_absolute_error(y.iloc[te], pred),
                         "MSE": mse, "RMSE": np.sqrt(mse)})
            oof.setdefault((scheme, name, rep), np.full(N, np.nan))[te] = pred
        print(f"{cv_names[scheme]}, {name}: done")

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "results_per_fold.csv", index=False)


# results table

summ = (res.groupby(["scheme", "model"])
        .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
             MSE_mean=("MSE", "mean"), MSE_std=("MSE", "std"),
             RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"))
        .reset_index())
summ.to_csv(RESULTS / "results_summary.csv", index=False)

table = []
for name in names:
    row = {"Model": name}
    for scheme in ["random", "spatial"]:
        s = summ[(summ.scheme == scheme) & (summ.model == name)].iloc[0]
        row[f"{scheme} MAE (km)"] = f"{s.MAE_mean:.2f} ± {s.MAE_std:.2f}"
        row[f"{scheme} MSE (km²)"] = f"{s.MSE_mean:.2f} ± {s.MSE_std:.2f}"
        row[f"{scheme} RMSE (km)"] = f"{s.RMSE_mean:.2f} ± {s.RMSE_std:.2f}"
    table.append(row)
table = pd.DataFrame(table).set_index("Model")
table.to_csv(RESULTS / "tables_2_3.csv")

print(f"\nResults (mean ± SD over {len(SEEDS) * N_SPLITS} splits)")
for scheme in ["random", "spatial"]:
    cols = [c for c in table.columns if c.startswith(scheme)]
    print(f"\n{cv_names[scheme]}:")
    print(table[cols].rename(columns=lambda c: c.replace(scheme + " ", "")).to_string())

print("\nChange relative to DR (negative = better):")
for scheme in ["random", "spatial"]:
    s = summ[summ.scheme == scheme].set_index("model")
    for name in names[1:]:
        d_rmse = 100 * (s.loc[name, "RMSE_mean"] / s.loc[names[0], "RMSE_mean"] - 1)
        d_mae = 100 * (s.loc[name, "MAE_mean"] / s.loc[names[0], "MAE_mean"] - 1)
        print(scheme, name, f"RMSE {d_rmse:+.1f}%, MAE {d_mae:+.1f}%")


# corrected t-test (Nadeau & Bengio 2003)

def corrected_ttest(a, b, n_train, n_test):
    d = a - b
    k = len(d)
    var = np.var(d, ddof=1) * (1.0 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var)
    return 2 * stats.t.sf(abs(t), df=k - 1)


tt = []
for scheme in ["random", "spatial"]:
    r = res[res.scheme == scheme]
    n_test = r["n_test"].mean()
    mlp = r[r.model == "MLP neural network"].sort_values(["repeat", "fold"])
    for name in names[:-1]:
        other = r[r.model == name].sort_values(["repeat", "fold"])
        for metric in ["MAE", "RMSE"]:
            a, b = mlp[metric].values, other[metric].values
            tt.append({"scheme": scheme, "comparison": f"MLP vs {name}",
                       "metric": metric,
                       "difference (MLP - model)": (a - b).mean(),
                       "MLP better": f"{(a < b).sum()}/{len(a)}",
                       "p (corrected)": corrected_ttest(a, b, N - n_test, n_test)})
tt = pd.DataFrame(tt)
tt.to_csv(RESULTS / "ttest_corrected.csv", index=False)
print("\nCorrected resampled t-test (Nadeau & Bengio, 2003):")
print(tt.to_string(index=False, float_format="%.3f"))


# coastline, borders and figure 5

NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"


def load_lines(filename):
    path = ROOT / "naturalearth" / filename
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(NE_URL + filename, path)
    lines = []
    for feat in json.loads(path.read_text(encoding="utf-8"))["features"]:
        geom = feat["geometry"]
        parts = [geom["coordinates"]] if geom["type"] == "LineString" else geom["coordinates"]
        for p in parts:
            a = np.asarray(p)
            lo, la = a[:, 0], a[:, 1]
            if ((lo > LON_MIN - 1) & (lo < LON_MAX + 1) & (la > LAT_MIN - 1) & (la < LAT_MAX + 1)).any():
                lines.append(a)
    return lines


coast = load_lines("ne_50m_coastline.geojson")
border = load_lines("ne_50m_admin_0_boundary_lines_land.geojson")

err = {}
for scheme in ["random", "spatial"]:
    per_rep = []
    for rep in range(1, len(SEEDS) + 1):
        e = np.abs(oof[(scheme, "MLP neural network", rep)] - y.values)
        per_rep.append(pd.Series(e).groupby(block.values).mean())
    err[scheme] = pd.concat(per_rep, axis=1).mean(axis=1)

block_tab = pd.DataFrame({"n": block.value_counts(), "MAE random": err["random"],
                          "MAE spatial": err["spatial"]}).sort_index()
block_tab.to_csv(RESULTS / "mlp_mae_per_block.csv")

cmap = LinearSegmentedColormap.from_list("blues", blues)
vmin = max(1.0, min(err["random"].min(), err["spatial"].min()))
vmax = max(err["random"].max(), err["spatial"].max())
norm = LogNorm(vmin=vmin, vmax=vmax)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
for ax, scheme, label in zip(axes, ["random", "spatial"], ["(a)", "(b)"]):
    for b, v in err[scheme].items():
        la, lo = map(int, b.split("_"))
        ax.add_patch(Rectangle((lo * BLOCK_DEG, la * BLOCK_DEG), BLOCK_DEG, BLOCK_DEG,
                               facecolor=cmap(norm(v)), edgecolor="white",
                               linewidth=1.0, zorder=1))
    for a in coast:
        ax.plot(a[:, 0], a[:, 1], color=dark, linewidth=0.6, zorder=3)
    for a in border:
        ax.plot(a[:, 0], a[:, 1], color=gray, linewidth=0.5,
                linestyle=(0, (3, 2)), zorder=3)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(1 / np.cos(np.deg2rad(43.5)))
    ax.set_xticks(range(LON_MIN, LON_MAX + 1))
    ax.set_yticks(range(LAT_MIN, LAT_MAX + 1))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.text(0.0, 1.02, f"{label} {cv_names[scheme]}", transform=ax.transAxes,
            fontweight="bold")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                  shrink=0.8, pad=0.02)
ticks = [t for t in [2, 3, 5, 10, 20, 50, 100, 200, 500] if vmin <= t <= vmax]
cb.set_ticks(ticks)
cb.set_ticklabels([str(t) for t in ticks])
cb.minorticks_off()
cb.set_label("MLP mean absolute error per 1° block (km, log scale)")
for ext in ["png", "pdf"]:
    fig.savefig(FIGURES / f"fig5_mlp_mae_per_block.{ext}", dpi=600, bbox_inches="tight")
plt.close(fig)

print("\nDone.")
