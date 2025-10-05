# Code created with help from Chatgpt 5.o and 4.o
# Help was needed with data processing and understanding

import pandas as pd
import numpy as np

# ----------------------------
# 1. Load datasets
# ----------------------------
kepler = pd.read_csv("kepler_data.csv")
k2 = pd.read_csv("k2_data.csv")
tess = pd.read_csv("tess_data.csv")

# Add mission labels
# kepler["mission"] = "Kepler"
# k2["mission"] = "K2"
# tess["mission"] = "TESS"

# Add misssing info, mass and semi-major axis
# Constants
G = 6.67430e-11  # gravitational constant in m^3 kg^-1 s^-2
R_sun = 6.957e8  # meters
M_sun = 1.9885e30  # kg
day_to_sec = 86400  # seconds in a day

def calc_stellar_mass(row):
    try:
        R_m = row['st_rad'] * R_sun   # convert stellar radius to meters
        logg_cgs = row['st_logg']     # log10(g) in cm/s^2
        g = 10**logg_cgs / 100        # convert to m/s^2
        M = g * R_m**2 / G            # mass in kg
        return M / M_sun               # convert to solar masses
    except:
        return np.nan

tess['st_mass'] = tess.apply(calc_stellar_mass, axis=1)

def calc_semi_major_axis(row):
    try:
        P_sec = row['pl_orbper'] * day_to_sec
        M_kg = row['st_mass'] * M_sun
        a_m = (G * M_kg * P_sec**2 / (4 * np.pi**2))**(1/3)
        return a_m / R_sun   # semi-major axis in solar radii
    except:
        return np.nan

tess['semi_major_axis'] = tess.apply(calc_semi_major_axis, axis=1)

# ----------------------------
# 2. Rename columns for unification
# ----------------------------
# Map Kepler columns (koi_*) to unified names
kepler_rename = {
    "kepid": "star_id",
    "kepoi_name": "planet_id",
    "koi_disposition": "disposition",
    "koi_period": "orbital_period",
    "koi_time0bk": "transit_epoch",
    "koi_duration": "transit_duration",
    "koi_depth": "transit_depth",
    "koi_prad": "planet_radius",
    "koi_sma": "semi_major_axis",
    "koi_teq": "planet_eqt",
    "koi_insol": "insolation",
    "koi_steff": "st_teff",
    "koi_slogg": "st_logg",
    "koi_srad": "st_rad",
    "koi_smass": "st_mass",
    "koi_kepmag": "mag",
    "ra": "ra",
    "dec": "dec"
}

# K2 and TESS mappings remain the same as before
k2_rename = {
    "pl_name": "planet_id",
    "disposition": "disposition",
    "pl_orbper": "orbital_period",
    "pl_tranmid": "transit_epoch",
    "pl_trandur": "transit_duration",
    "pl_trandep": "transit_depth",
    "pl_rade": "planet_radius",
    "pl_orbsmax": "semi_major_axis",
    "pl_eqt": "planet_eqt",
    "pl_insol": "insolation",
    "st_teff": "st_teff",
    "st_logg": "st_logg",
    "st_rad": "st_rad",
    "st_mass": "st_mass",
    "sy_kepmag": "mag",
    "ra": "ra",
    "dec": "dec"
}

tess_rename = {
    "toi":"planet_id", 
    "tfopwg_disp":"disposition", 
    "pl_orbper":"orbital_period",
    "pl_tranmid":"transit_epoch",
    "pl_trandurh":"transit_duration", 
    "pl_trandep":"transit_depth",
    "pl_rade":"planet_radius", 
    "pl_insol":"insolation", 
    "pl_eqt":"planet_eqt", 
    "st_teff":"st_teff", 
    "st_logg":"st_logg",
    "st_rad":"st_rad",
    "st_tmag":"mag",
    "ra":"ra", 
    "dec":"dec"
} # missing - st_mass, semi-major axis - can be derived, so will be derived

# Apply renames
kepler = kepler.rename(columns=kepler_rename)

k2 = k2.rename(columns=k2_rename)
tess = tess.rename(columns=tess_rename)

# Merge based on common columns
common_cols = [
    "planet_id", "disposition", "orbital_period", "transit_epoch",
    "transit_duration", "transit_depth", "planet_radius", "semi_major_axis", 
    "planet_eqt", "insolation", "st_teff", "st_logg",
    "st_rad", "st_mass", "mag", "ra", "dec"
]

k2 = k2[common_cols]
k2["disposition"] = k2["disposition"].str.upper().map({
    "CONFIRMED": 0, "CANDIDATE": 1, "FALSE POSITIVE": 2
}) #replace disposition with new mapping]

tess = tess[common_cols]
tess["disposition"] = tess["disposition"].str.upper().map({
    "KP": 0, "CP": 0, "PC": 1, "APC": 1, "FP": 2,
}) #replace disposition with new mapping

kepler = kepler[common_cols]
kepler["disposition"] = kepler["disposition"].str.upper().map({
    "CONFIRMED": 0, "CANDIDATE": 1, "FALSE POSITIVE": 2
}) #replace disposition with new mapping

# ----------------------------
# Merge all three datasets
# ----------------------------
df_all = pd.concat([kepler, k2, tess], ignore_index=True)

# ----------------------------
# 5. Encode target and categorical variables
# ----------------------------
df_all = df_all.dropna(subset=["orbital_period", "planet_radius", "st_teff", "st_rad", "st_mass"])

# One-hot encode mission
# df_all = pd.get_dummies(df_all, columns=["mission"])
# df_all.replace(True, 1, inplace=True)
# df_all.replace(False, 0, inplace=True)


# ----------------------------
# 6. Reset index and save
# ----------------------------
df_all.reset_index(drop=True, inplace=True)
df_all.to_csv("combined_data.csv", index=False)

print("✅ ML-ready dataset created for Kepler (koi_*), K2, and TESS")
print("Shape:", df_all.shape)
print("Columns:", list(df_all.columns))
