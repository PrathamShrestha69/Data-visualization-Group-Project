import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# SECTION 1 — LOAD RAW FILES
print("=" * 65)
print("STEP 1: Loading raw datasets")
print("=" * 65)

nsc_raw  = pd.read_csv("nsc_nepal_earthquakes_raw.csv")
usgs_raw = pd.read_csv("nepal_earthquakes_1990_2026.csv")
master   = pd.read_csv("nepal_seismicity_master.csv")

print(f"  NSC raw    : {nsc_raw.shape[0]:>5} rows x {nsc_raw.shape[1]} cols")
print(f"  USGS raw   : {usgs_raw.shape[0]:>5} rows x {usgs_raw.shape[1]} cols")
print(f"  Master     : {master.shape[0]:>5} rows x {master.shape[1]} cols")


# SECTION 2 — CLEAN & NORMALISE NSC RAW
print("\n" + "=" * 65)
print("STEP 2: Cleaning NSC dataset")
print("=" * 65)

nsc = nsc_raw.copy()

# 2a. Parse datetime — combine date + time_utc
nsc["time_utc"] = nsc["time_utc"].fillna("00:00")          # 1 null → midnight
nsc["datetime"] = pd.to_datetime(
    nsc["date"].str.strip() + " " + nsc["time_utc"].str.strip(),
    format="%Y-%m-%d %H:%M",
    errors="coerce",
    utc=True
)
bad_dates = nsc["datetime"].isnull().sum()
print(f"  Unparseable datetime rows: {bad_dates}")

# 2b. Drop rows with no usable datetime
nsc = nsc.dropna(subset=["datetime"]).reset_index(drop=True)

# 2c. Rename to unified schema
nsc = nsc.rename(columns={
    "latitude"  : "lat",
    "longitude" : "lon",
    "magnitude" : "mag",
    "epicenter" : "place",
})

# 2d. Add source tag and depth placeholder (NSC doesn't report depth)
nsc["source"]   = "nsc"
nsc["depth"]    = np.nan    
nsc["mag_type"] = "ml"      

# 2e. Keep only unified columns
nsc = nsc[["datetime", "lat", "lon", "depth", "mag", "mag_type", "place", "source"]]

# 2f. Magnitude sanity filter
before = len(nsc)
nsc = nsc[(nsc["mag"] >= 2.0) & (nsc["mag"] <= 10.0)]
print(f"  Rows removed by magnitude filter: {before - len(nsc)}")
print(f"  NSC cleaned shape : {nsc.shape}")



# SECTION 3 — CLEAN & NORMALISE USGS RAW
print("\n" + "=" * 65)
print("STEP 3: Cleaning USGS dataset")
print("=" * 65)

usgs = usgs_raw.copy()

# 3a. Parse datetime
usgs["datetime"] = pd.to_datetime(usgs["time"], utc=True, errors="coerce")
bad_dates = usgs["datetime"].isnull().sum()
print(f"  Unparseable datetime rows: {bad_dates}")
usgs = usgs.dropna(subset=["datetime"])

# 3b. Keep only earthquake type (sanity check)
usgs = usgs[usgs["type"] == "earthquake"]

# 3c. Rename to unified schema
usgs = usgs.rename(columns={
    "latitude"  : "lat",
    "longitude" : "lon",
    "magType"   : "mag_type",
})

# 3d. Add source tag and keep unified columns
usgs["source"] = "usgs"
usgs = usgs[["datetime", "lat", "lon", "depth", "mag", "mag_type", "place", "source"]]

# 3e. Depth — clip negative values (surface misreports) to 0
usgs["depth"] = usgs["depth"].clip(lower=0)

# 3f. Magnitude sanity filter
before = len(usgs)
usgs = usgs[(usgs["mag"] >= 2.0) & (usgs["mag"] <= 10.0)]
print(f"  Rows removed by magnitude filter: {before - len(usgs)}")
print(f"  USGS cleaned shape: {usgs.shape}")



# SECTION 4 — MERGE NSC + USGS WITH DEDUPLICATION
print("\n" + "=" * 65)
print("STEP 4: Merging NSC + USGS with deduplication")
print("=" * 65)

combined = pd.concat([usgs, nsc], ignore_index=True)
print(f"  Combined before dedup: {len(combined)} rows")

# Sort by datetime so earliest record wins during dedup
combined = combined.sort_values("datetime").reset_index(drop=True)

# Ensure lat/lon are numeric after concat
combined["lat"] = pd.to_numeric(combined["lat"], errors="coerce")
combined["lon"] = pd.to_numeric(combined["lon"], errors="coerce")
combined = combined.dropna(subset=["lat", "lon"])

# Deduplication strategy:
#   Two records = same earthquake if within:
#     - 60 seconds  (rounded to 1-min bucket)
#     - ~11 km grid (rounded to 0.1 degree)
#     - 0.5 magnitude (rounded to nearest integer)
#   Prefer USGS record (source_rank=0) when both exist

combined["_dt_r"]       = combined["datetime"].dt.round("min")
combined["_lat_r"]      = combined["lat"].round(1)
combined["_lon_r"]      = combined["lon"].round(1)
combined["_mag_r"]      = combined["mag"].round(0)
combined["source_rank"] = combined["source"].map({"usgs": 0, "nsc": 1})

combined = combined.sort_values(
    ["_dt_r", "_lat_r", "_lon_r", "_mag_r", "source_rank"]
)

dedup_cols = ["_dt_r", "_lat_r", "_lon_r", "_mag_r"]
combined = combined.drop_duplicates(subset=dedup_cols, keep="first")
combined = combined.drop(columns=["_dt_r", "_lat_r", "_lon_r", "_mag_r", "source_rank"])
combined = combined.reset_index(drop=True)

print(f"  Combined after dedup : {len(combined)} rows")
print(f"  Source breakdown     : {combined['source'].value_counts().to_dict()}")



# SECTION 5 — ENRICH FROM MASTER (depth fill + rolling features)
print("\n" + "=" * 65)
print("STEP 5: Enriching from seismicity master")
print("=" * 65)

master_clean = master.copy()
master_clean["datetime"] = pd.to_datetime(master_clean["dt"], utc=True, errors="coerce")
master_clean = master_clean.dropna(subset=["datetime"])

# Build fuzzy join keys on both dataframes
for df in [combined, master_clean]:
    df["_dt_r"]  = df["datetime"].dt.round("min")
    df["_lat_r"] = df["lat"].round(1)
    df["_lon_r"] = df["lon"].round(1)

feature_cols = [
    "_dt_r", "_lat_r", "_lon_r",
    "depth",                         # to fill missing NSC depths
    "rolling_count_7d",
    "rolling_count_30d",
    "rolling_mean_mag_30d",
    "days_since_last_major",
    "is_major",
]

master_sub = (
    master_clean[feature_cols]
    .drop_duplicates(subset=["_dt_r", "_lat_r", "_lon_r"])
    .rename(columns={"depth": "depth_master"})
)

combined = combined.merge(
    master_sub,
    on=["_dt_r", "_lat_r", "_lon_r"],
    how="left"
)

# Fill depth nulls from master, then use median for any remainder
depth_before = combined["depth"].isnull().sum()
combined["depth"] = combined["depth"].fillna(combined["depth_master"])
depth_after = combined["depth"].isnull().sum()
print(f"  Depth nulls filled from master : {depth_before - depth_after}")

median_depth = combined["depth"].median()
combined["depth"] = combined["depth"].fillna(median_depth)
print(f"  Remaining depth nulls (filled with median {median_depth:.1f} km): {combined['depth'].isnull().sum()}")

# Fill rolling feature NaNs with 0 (events outside master window)
for col in ["rolling_count_7d", "rolling_count_30d",
            "rolling_mean_mag_30d", "days_since_last_major", "is_major"]:
    combined[col] = combined[col].fillna(0)

# Drop helper join keys
combined = combined.drop(columns=["_dt_r", "_lat_r", "_lon_r", "depth_master"])
print(f"  Shape after enrichment: {combined.shape}")


# SECTION 6 — FEATURE ENGINEERING
print("\n" + "=" * 65)
print("STEP 6: Feature Engineering")
print("=" * 65)

df = combined.copy()

#Temporal features
df["year"]        = df["datetime"].dt.year
df["month"]       = df["datetime"].dt.month
df["day"]         = df["datetime"].dt.day
df["hour"]        = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek      # 0 = Monday
df["day_name"]    = df["datetime"].dt.day_name()
df["month_name"]  = df["datetime"].dt.month_name()
df["quarter"]     = df["datetime"].dt.quarter
df["decade"]      = (df["year"] // 10) * 10

#Magnitude classification (USGS / IASPEI scale)
def mag_class(m):
    if   m < 3.0: return "Minor (<3.0)"
    elif m < 4.0: return "Light (3.0-3.9)"
    elif m < 5.0: return "Moderate (4.0-4.9)"
    elif m < 6.0: return "Strong (5.0-5.9)"
    elif m < 7.0: return "Major (6.0-6.9)"
    else:         return "Great (>=7.0)"

df["mag_class"] = df["mag"].apply(mag_class)

mag_order = {
    "Minor (<3.0)"       : 1,
    "Light (3.0-3.9)"    : 2,
    "Moderate (4.0-4.9)" : 3,
    "Strong (5.0-5.9)"   : 4,
    "Major (6.0-6.9)"    : 5,
    "Great (>=7.0)"      : 6,
}
df["mag_class_order"] = df["mag_class"].map(mag_order)

#Depth classification 
def depth_class(d):
    if   d <= 70:  return "Shallow (<=70 km)"
    elif d <= 300: return "Intermediate (70-300 km)"
    else:          return "Deep (>300 km)"

df["depth_class"] = df["depth"].apply(depth_class)

#Energy estimation: log10(E) = 5.24 + 1.44 * M  (Gutenberg-Richter)
df["energy_joules"] = 10 ** (5.24 + 1.44 * df["mag"])

# Nepal meteorological seasons 
def nepal_season(month):
    if   month in [12, 1, 2]:    return "Winter"
    elif month in [3, 4, 5]:     return "Pre-Monsoon"
    elif month in [6, 7, 8, 9]:  return "Monsoon"
    else:                         return "Post-Monsoon"

df["nepal_season"] = df["month"].apply(nepal_season)

#Haversine distance from Kathmandu (27.7172N, 85.3240E) 
KTM_LAT, KTM_LON = 27.7172, 85.3240

def haversine_km(lat, lon, ref_lat=KTM_LAT, ref_lon=KTM_LON):
    R = 6371.0
    phi1  = np.radians(ref_lat)
    phi2  = np.radians(lat)
    dphi  = np.radians(lat - ref_lat)
    dlam  = np.radians(lon - ref_lon)
    a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

df["dist_from_ktm_km"] = df.apply(
    lambda r: haversine_km(r["lat"], r["lon"]), axis=1
).round(1)

#Proximity zone 
def prox_zone(d):
    if   d <= 50:  return "Near (<50 km)"
    elif d <= 150: return "Regional (50-150 km)"
    elif d <= 300: return "Distant (150-300 km)"
    else:          return "Far (>300 km)"

df["proximity_zone"] = df["dist_from_ktm_km"].apply(prox_zone)

#is_major override — any mag >= 6.0 is major 
df["is_major"] = df["is_major"].astype(int)
df.loc[df["mag"] >= 6.0, "is_major"] = 1

#Seismic moment (Newton-metres): Mo = 10^(1.5M + 9.1) 
df["seismic_moment_Nm"] = 10 ** (1.5 * df["mag"] + 9.1)

print("  Feature columns added:")
new_cols = [
    "year", "month", "day", "hour", "day_of_week", "day_name",
    "month_name", "quarter", "decade",
    "mag_class", "mag_class_order",
    "depth_class", "energy_joules", "nepal_season",
    "dist_from_ktm_km", "proximity_zone", "seismic_moment_Nm",
]
for c in new_cols:
    print(f"    + {c}")



# SECTION 7 — FINAL QUALITY CHECK
print("\n" + "=" * 65)
print("STEP 7: Final Quality Check")
print("=" * 65)

# Events outside Nepal + 2-degree buffer (kept — border seismicity is valid)
out_bbox = df[
    (df["lat"] < 24) | (df["lat"] > 33) |
    (df["lon"] < 77) | (df["lon"] > 91)
]
print(f"  Events outside Nepal +-2 deg buffer (kept): {len(out_bbox)}")

# Exact duplicate check
dup_check = df.duplicated(subset=["datetime", "lat", "lon"]).sum()
print(f"  Exact duplicate rows                       : {dup_check}")

# Null summary
null_summary = df.isnull().sum()
null_summary = null_summary[null_summary > 0]
if len(null_summary) == 0:
    print("  No remaining nulls — dataset is clean.")
else:
    print(f"  Remaining nulls:\n{null_summary}")

print(f"\n  Final dataset shape : {df.shape}")
print(f"  Date range          : {df['datetime'].min().date()} -> {df['datetime'].max().date()}")
print(f"  Magnitude range     : {df['mag'].min():.1f} – {df['mag'].max():.1f}")
print(f"  Depth range (km)    : {df['depth'].min():.1f} – {df['depth'].max():.1f}")
print(f"  Source breakdown    : {df['source'].value_counts().to_dict()}")



# SECTION 8 — EXPORT
print("\n" + "=" * 65)
print("STEP 8: Exporting Tableau-ready CSV")
print("=" * 65)

df = df.sort_values("datetime").reset_index(drop=True)

# Human-readable datetime string (Tableau imports cleanly)
df["datetime_str"] = df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")

# Final column order — logical grouping for Tableau
final_cols = [
    # Temporal
    "datetime_str", "year", "month", "month_name", "quarter", "decade",
    "day", "hour", "day_of_week", "day_name", "nepal_season",
    # Spatial
    "lat", "lon", "place", "depth", "depth_class",
    "dist_from_ktm_km", "proximity_zone",
    # Seismic attributes
    "mag", "mag_type", "mag_class", "mag_class_order",
    "energy_joules", "seismic_moment_Nm",
    # Flags & rolling features (from master)
    "is_major", "rolling_count_7d", "rolling_count_30d",
    "rolling_mean_mag_30d", "days_since_last_major",
    # Provenance
    "source",
]

df_out = df[final_cols]
output_path = "nepal_earthquakes_FINAL.csv"
df_out.to_csv(output_path, index=False)

print(f"  Saved  -> {output_path}")
print(f"  Rows   : {len(df_out)}")
print(f"  Cols   : {len(df_out.columns)}")
print("\n  Full column listing:")
for i, c in enumerate(df_out.columns, 1):
    print(f"    {i:>2}. {c}")

print("\n" + "=" * 65)
print("  DONE — import nepal_earthquakes_FINAL.csv into Tableau")
print("=" * 65)