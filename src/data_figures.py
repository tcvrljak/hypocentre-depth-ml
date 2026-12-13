from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# data

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "earthquakes_2000_2025.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
cols = ["latitude", "longitude", "depth", "mag"]

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)
if "type" in df.columns:
    df = df[df["type"] == "earthquake"].copy()
for c in cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=cols)
df = df[df["depth"] >= 0]

print("Events:", len(df))


# table 1

table1 = df[["latitude", "longitude", "mag", "depth"]].agg(["mean", "std", "min", "median", "max"]).T
table1.index = ["Latitude (°N)", "Longitude (°E)", "Magnitude", "Hypocentre depth (km)"]
table1.columns = ["Mean", "Standard deviation", "Minimum", "Median", "Maximum"]
table1.to_csv(RESULTS / "table_1.csv", float_format="%.2f")
print()
print(table1.to_string(float_format="%.2f"))


# figure 3

depth = df["depth"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

axes[0].hist(depth[depth <= 60], bins=np.arange(0, 62, 2), edgecolor="black", linewidth=0.6)
axes[0].axvline(depth.mean(), linestyle="--", linewidth=1.5,
                label=f"Mean = {depth.mean():.2f} km")
axes[0].axvline(depth.median(), linestyle=":", linewidth=1.8,
                label=f"Median = {depth.median():.2f} km")
axes[0].set_xlabel("Hypocentre depth (km)")
axes[0].set_ylabel("Number of earthquakes")
axes[0].set_xlim(0, 60)
axes[0].grid(alpha=0.25)
axes[0].legend()
axes[0].text(0.5, -0.20, "(a) Depths up to 60 km", transform=axes[0].transAxes,
             ha="center", va="top", fontsize=12)

axes[1].hist(depth, bins=np.linspace(0, depth.max(), 70), edgecolor="black", linewidth=0.5)
axes[1].set_yscale("log")
axes[1].set_xlabel("Hypocentre depth (km)")
axes[1].set_ylabel("Number of earthquakes — logarithmic scale")
axes[1].set_xlim(0, depth.max())
axes[1].grid(alpha=0.25)
axes[1].text(0.5, -0.20, "(b) Full depth range", transform=axes[1].transAxes,
             ha="center", va="top", fontsize=12)

fig.tight_layout(rect=[0, 0.08, 1, 0.94])
for ext in ["png", "pdf"]:
    fig.savefig(FIGURES / f"fig3_depth_histogram.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)


# figure 4

def marker_size(mag):
    return 8 + 9 * np.maximum(mag - 1.8, 0) ** 2


fig, ax = plt.subplots(figsize=(9, 8))
ax.scatter(df["longitude"], df["latitude"], s=marker_size(df["mag"]), color="C0",
           alpha=0.45, edgecolors="none")
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_xlim(12, 20)
ax.set_ylim(40, 47)
ax.set_xticks(np.arange(12, 21, 1))
ax.set_yticks(np.arange(40, 48, 1))
ax.grid(alpha=0.3)
ax.set_aspect(1 / np.cos(np.deg2rad(df["latitude"].mean())))

for m in [2, 3, 4, 5, 6]:
    ax.scatter([], [], s=marker_size(m), color="C0", alpha=0.6, edgecolors="none",
               label=f"M {m}")
ax.legend(title="Magnitude", loc="lower left", frameon=True)

fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(FIGURES / f"fig4_epicentre_map.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nDone.")
