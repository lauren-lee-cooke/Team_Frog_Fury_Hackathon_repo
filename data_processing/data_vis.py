import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

#KEPLER
# This datset was produced by the NASA Exoplanet Archive  http://exoplanetarchive.ipac.caltech.edu
# Sat Oct  4 00:09:01 2025
# K2
# This file was produced by the NASA Exoplanet Archive  http://exoplanetarchive.ipac.caltech.edu
# Sat Oct  4 02:29:50 2025
#TESS
# This file was produced by the NASA Exoplanet Archive  http://exoplanetarchive.ipac.caltech.edu
# Sat Oct  4 02:30:58 2025

df_full = pd.read_csv("kepler_data.csv")

num_rows = np.shape(df_full)[0]
num_cols = np.shape(df_full)[1]

col_headings = list(df_full.columns)

df = df_full.dropna(subset=["koi_period", "koi_prad", "koi_teq", "koi_disposition",
                       "koi_steff", "koi_srad", "koi_smet", "ra", "dec", "koi_kepmag"])

# Group entries by their KOI disposition
groups = df.groupby("koi_disposition")

# Access each group by key:
false_positives = groups.get_group("FALSE POSITIVE")
positives = groups.get_group("CONFIRMED")
candidates = groups.get_group("CANDIDATE")

print("False positives:", len(false_positives))
print("Confirmed planets:", len(positives))
print("Candidates:", len(candidates))

# Set consistent plot style
plt.style.use("seaborn-v0_8-whitegrid")

# Define a consistent color map for dispositions
disposition_colors = {
    "CONFIRMED": "tab:blue",
    "CANDIDATE": "tab:orange",
    "FALSE POSITIVE": "tab:red"
}

# === 1. Planet Radius vs Orbital Period ===
plt.figure(figsize=(8, 6))
for disp, group in df.groupby("koi_disposition"):
    plt.scatter(group["koi_period"], group["koi_prad"],
                label=disp, color=disposition_colors.get(disp, "gray"),
                alpha=0.6, s=20)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Orbital Period (days)")
plt.ylabel("Planet Radius (Earth radii)")
plt.title("Planet Radius vs Orbital Period (colored by Disposition)")
plt.legend()
plt.tight_layout()
plt.savefig("figs/PlanetRad_OrbitPeriod")

# === 2. Planet Equilibrium Temperature Distribution ===
plt.figure(figsize=(8, 5))
for disp, group in df.groupby("koi_disposition"):
    plt.hist(group["koi_teq"], bins=40,
             color=disposition_colors.get(disp, "gray"),
             alpha=0.6, label=disp)
plt.xlabel("Equilibrium Temperature (K)")
plt.ylabel("Count")
plt.title("Distribution of Planet Equilibrium Temperatures")
plt.legend()
plt.tight_layout()
plt.savefig("figs/PlanetEquTemp")

# === 3. Stellar Effective Temperature vs Stellar Radius ===
plt.figure(figsize=(8, 6))
for disp, group in df.groupby("koi_disposition"):
    plt.scatter(group["koi_steff"], group["koi_srad"],
                label=disp, color=disposition_colors.get(disp, "gray"),
                alpha=0.6, s=20)
plt.gca().invert_xaxis()  # HR-style diagram
plt.xlabel("Stellar Effective Temperature (K)")
plt.ylabel("Stellar Radius (Solar radii)")
plt.title("Host Star Properties (Teff vs Radius, colored by Disposition)")
plt.legend()
plt.tight_layout()
plt.savefig("figs/Teff_Radius")

# === 4. Stellar Metallicity vs Planet Radius ===
plt.figure(figsize=(8, 6))
for disp, group in df.groupby("koi_disposition"):
    plt.scatter(group["koi_smet"], group["koi_prad"],
                label=disp, color=disposition_colors.get(disp, "gray"),
                alpha=0.6, s=20)
plt.xlabel("Stellar Metallicity [Fe/H]")
plt.ylabel("Planet Radius (Earth radii)")
plt.title("Planet Radius vs Stellar Metallicity")
plt.legend()
plt.tight_layout()
plt.savefig("figs/PlanetRad_StellarMetal")

# === 5. Disposition Counts ===
plt.figure(figsize=(6, 5))
counts = df["koi_disposition"].value_counts()
colors = [disposition_colors.get(d, "gray") for d in counts.index]
plt.bar(counts.index, counts.values, color=colors, edgecolor="black")
plt.xlabel("Disposition")
plt.ylabel("Number of KOIs")
plt.title("Kepler Object Dispositions")
plt.tight_layout()
plt.savefig("figs/KOD")

# === 6. Sky Map of KOIs ===
plt.figure(figsize=(8, 6))
for disp, group in df.groupby("koi_disposition"):
    plt.scatter(group["ra"], group["dec"],
                color=disposition_colors.get(disp, "gray"),
                label=disp, alpha=0.5, s=10)
plt.xlabel("Right Ascension (deg)")
plt.ylabel("Declination (deg)")
plt.title("Sky Distribution of Kepler Objects of Interest")
plt.legend()
plt.tight_layout()
plt.savefig("figs/SkyDistr_KOI")

# === 7. Correlation Heatmap ===
cols = ["koi_prad", "koi_teq", "koi_srad", "koi_smass", "koi_smet", "koi_period"]
corr = df[cols].corr()

plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap="coolwarm", interpolation="none", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
plt.yticks(range(len(cols)), cols)
plt.title("Correlation Heatmap of KOI Parameters")
plt.tight_layout()
plt.savefig("figs/CorrHeatmap")