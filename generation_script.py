"""
generation_script.py

Synthetic Mahanadi-basin-inspired FLOOD-DETECTION dataset generator.

IMPORTANT:
- This script generates entirely SYNTHETIC data. No real CWC / Odisha WRD
  station records are copied. Only public, aggregate order-of-magnitude
  reference values (basin average rainfall, discharge magnitude, gauge-datum
  heterogeneity, reservoir-release magnitude) were used, during the design
  phase, to calibrate plausible ranges.
- Task framing: FLOOD DETECTION / EVENT CLASSIFICATION. flood_event for
  (station, day t) is generated purely from information available on day t
  itself (including backward-looking accumulations ending at t). No future
  information is used anywhere in this script.
- All generative parameters (weights, interaction terms, noise scales) are
  defined only in this script/config. They are NOT written to the output
  CSV, and no intermediate risk_score / z-scored columns are exported.
- Fully reproducible: one MASTER_SEED drives deterministic per-station
  sub-seeds via numpy's SeedSequence.

Output: a pandas DataFrame with exactly 50,000 rows and the 20 approved
columns, in the approved order.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# 0. GLOBAL CONFIG / REPRODUCIBILITY
# ---------------------------------------------------------------------------

MASTER_SEED = 20260914          # fixed master seed (date-coded, arbitrary but fixed)
N_STATIONS = 20
N_DAYS = 2500                   # consecutive daily records per station
START_DATE = datetime(2016, 1, 1)   # fictional start date for the shared calendar

TARGET_FLOOD_RATE_LOW = 0.08
TARGET_FLOOD_RATE_HIGH = 0.15
TARGET_FLOOD_RATE_MID = 0.11     # calibration goal for the sigmoid intercept

FINAL_COLUMNS = [
    "station_id", "station_name", "date",
    "rainfall_24h_mm", "rainfall_7d_mm", "rainfall_30d_mm",
    "river_discharge_m3s", "water_level_m", "water_level_change_24h_m",
    "soil_moisture_pct", "elevation_m", "drainage_capacity_index",
    "urbanization_pct", "impervious_surface_pct", "land_cover",
    "humidity_pct", "upstream_reservoir_release_m3s", "distance_to_river_km",
    "day_of_year", "flood_event",
]

# Master RNG spawns independent, reproducible per-station streams.
_master_seq = np.random.SeedSequence(MASTER_SEED)
_station_seqs = _master_seq.spawn(N_STATIONS)
STATION_RNGS = [np.random.default_rng(s) for s in _station_seqs]
GLOBAL_RNG = np.random.default_rng(_master_seq.spawn(1)[0])  # for label generation noise

# ---------------------------------------------------------------------------
# 1. STATION TABLE (fictional Mahanadi-basin-inspired stations)
# ---------------------------------------------------------------------------

UPPER_NAMES = ["Pharsitola", "Nagrighat", "Sindhukhal", "Rudragada", "Mandarighat", "Deogaon"]
MID_NAMES = ["Baitarpur", "Mahanjor", "Hirandhara", "Sonabera", "Belpahari",
             "Chandragiri", "Amleshwarpur", "Dharamgada"]
LOWER_NAMES = ["Kusumtola", "Jagatpuram", "Khordabera", "Sagargaon", "Deltapur", "Marshyghat"]

ARCHETYPES = (["upper"] * 6) + (["mid"] * 8) + (["lower"] * 6)
NAMES = UPPER_NAMES + MID_NAMES + LOWER_NAMES


def build_station_table():
    """Static, per-station parameters. Uses a dedicated RNG stream (station 0's
    substream reserved implicitly via GLOBAL_RNG) so station-table randomness
    is also reproducible from MASTER_SEED."""
    rng = np.random.default_rng(_master_seq.spawn(1)[0])
    stations = []
    for i in range(N_STATIONS):
        archetype = ARCHETYPES[i]
        name = NAMES[i]
        sid = f"STN_{i+1:02d}"

        if archetype == "upper":
            elevation = rng.uniform(150, 320)
            baseflow = rng.uniform(20, 90)          # m3/s dry-season baseflow
            flood_scale = rng.uniform(500, 1400)    # m3/s achievable monsoon peak
            water_base = rng.uniform(2, 8)           # local datum baseline (m)
            water_amp = rng.uniform(3, 7)            # max plausible rise (m)
            urban_start = rng.uniform(5, 25)
            reservoir_linked = False
            station_lag = 0
        elif archetype == "mid":
            elevation = rng.uniform(60, 150)
            baseflow = rng.uniform(150, 400)
            flood_scale = rng.uniform(3000, 9000)
            water_base = rng.uniform(4, 15)
            water_amp = rng.uniform(6, 12)
            urban_start = rng.uniform(15, 55)
            reservoir_linked = True
            station_lag = rng.integers(1, 2)  # 1-day lag downstream of reservoir
        else:  # lower
            elevation = rng.uniform(20, 60)
            baseflow = rng.uniform(300, 700)
            flood_scale = rng.uniform(9000, 27000)
            water_base = rng.uniform(6, 22)
            water_amp = rng.uniform(8, 16)
            urban_start = rng.uniform(30, 85)
            reservoir_linked = True
            station_lag = rng.integers(2, 4)  # further downstream, more lag

        drainage_capacity = rng.beta(2, 2) * 0.75 + 0.2   # -> [0.2, 0.95]
        # Lower elevation / more urbanized stations tend toward slightly worse
        # drainage infrastructure relative to demand (logical coupling, not leakage
        # into the label directly -- drainage_capacity_index remains its own column).
        drainage_capacity = np.clip(
            drainage_capacity - 0.10 * (urban_start / 100.0), 0.15, 0.95
        )

        urban_drift_per_year = rng.uniform(0.0, 3.0)   # pct-points/year
        distance_to_river = rng.uniform(0.1, 15.0)

        rainfall_multiplier = (
            rng.uniform(1.05, 1.25) if archetype == "upper" else rng.uniform(0.9, 1.1)
        )

        if urban_start > 55:
            land_cover_weights = {"urban": 0.5, "agriculture": 0.3, "wetland": 0.1,
                                   "forest": 0.05, "barren": 0.05}
        elif urban_start > 25:
            land_cover_weights = {"agriculture": 0.45, "urban": 0.25, "forest": 0.15,
                                   "wetland": 0.10, "barren": 0.05}
        else:
            land_cover_weights = {"forest": 0.45, "agriculture": 0.30, "wetland": 0.10,
                                   "barren": 0.10, "urban": 0.05}
        init_land_cover = rng.choice(list(land_cover_weights.keys()),
                                      p=list(land_cover_weights.values()))

        stations.append(dict(
            station_id=sid, station_name=name, archetype=archetype,
            elevation_m=elevation, baseflow=baseflow, flood_scale=flood_scale,
            water_base=water_base, water_amp=water_amp,
            drainage_capacity_index=drainage_capacity,
            urban_start=urban_start, urban_drift_per_year=urban_drift_per_year,
            distance_to_river_km=distance_to_river,
            rainfall_multiplier=rainfall_multiplier,
            reservoir_linked=reservoir_linked, station_lag=station_lag,
            init_land_cover=init_land_cover, land_cover_weights=land_cover_weights,
        ))
    return stations


STATIONS = build_station_table()

# ---------------------------------------------------------------------------
# 2. SHARED CALENDAR
# ---------------------------------------------------------------------------

DATES = [START_DATE + timedelta(days=i) for i in range(N_DAYS)]
DAY_OF_YEAR = np.array([d.timetuple().tm_yday for d in DATES])


def seasonal_wet_prob(doy):
    """Baseline probability of a wet day given day-of-year, monsoon-shaped."""
    monsoon_center = 195.0   # mid-July-ish
    monsoon_width = 55.0
    bump = np.exp(-0.5 * ((doy - monsoon_center) / monsoon_width) ** 2)
    return 0.06 + 0.55 * bump


def seasonal_rain_scale(doy):
    """Gamma scale parameter (mean wet-day intensity driver), monsoon-shaped."""
    monsoon_center = 195.0
    monsoon_width = 55.0
    bump = np.exp(-0.5 * ((doy - monsoon_center) / monsoon_width) ** 2)
    return 3.5 + 21.0 * bump


WET_PROB = seasonal_wet_prob(DAY_OF_YEAR)
RAIN_SCALE = seasonal_rain_scale(DAY_OF_YEAR)

# ---------------------------------------------------------------------------
# 3. RAINFALL: seasonal Markov wet/dry chain + Gamma intensity
# ---------------------------------------------------------------------------


def simulate_rainfall(rng, station):
    rainfall = np.zeros(N_DAYS)
    wet_yesterday = False
    for t in range(N_DAYS):
        base_p = WET_PROB[t]
        # Markov persistence: wet days more likely to be followed by wet days.
        p_wet = min(0.88, base_p + 0.18) if wet_yesterday else base_p
        is_wet = rng.random() < p_wet
        if is_wet:
            shape = 1.6
            scale = 0.70 * RAIN_SCALE[t] * station["rainfall_multiplier"]
            amount = rng.gamma(shape, scale)
            # rare extreme depression-driven spike
            if rng.random() < 0.003:
                amount *= rng.uniform(1.5, 2.3)
            rainfall[t] = amount
        else:
            rainfall[t] = 0.0
        wet_yesterday = is_wet
    return np.clip(rainfall, 0, 200)


RAINFALL = {st["station_id"]: simulate_rainfall(STATION_RNGS[i], st)
            for i, st in enumerate(STATIONS)}

# ---------------------------------------------------------------------------
# 4. ROLLING (BACKWARD-ONLY) RAINFALL ACCUMULATIONS
# ---------------------------------------------------------------------------


def rolling_backward_sum(arr, window):
    """Trailing sum over [t-window+1, t], using only past+current values.
    Partial windows at the start of the series are handled with min_periods=1
    (documented boundary condition, not a leak)."""
    s = pd.Series(arr)
    return s.rolling(window=window, min_periods=1).sum().to_numpy()


RAIN_7D = {sid: rolling_backward_sum(RAINFALL[sid], 7) for sid in RAINFALL}
RAIN_30D = {sid: rolling_backward_sum(RAINFALL[sid], 30) for sid in RAINFALL}

# ---------------------------------------------------------------------------
# 5. BASIN-WIDE UPPER-CATCHMENT SIGNAL (feeds the reservoir-release model)
# ---------------------------------------------------------------------------

UPPER_IDS = [st["station_id"] for st in STATIONS if st["archetype"] == "upper"]
basin_rain_7d_avg = np.mean([RAIN_7D[sid] for sid in UPPER_IDS], axis=0)  # length N_DAYS

# ---------------------------------------------------------------------------
# 6. RESERVOIR RELEASE (Hirakud-analog managed release, lagged, station-specific)
# ---------------------------------------------------------------------------


def simulate_reservoir_release(rng, station):
    release = np.zeros(N_DAYS)
    if not station["reservoir_linked"]:
        # Upper-catchment stations sit above the (fictional) reservoir: only
        # small local/tributary "release-like" flow component, no managed gate signal.
        baseline = rng.uniform(50, 250)
        noise = rng.normal(0, baseline * 0.08, N_DAYS)
        release = np.clip(baseline + noise, 10, 500)
        return release

    lag = station["station_lag"]
    baseline = rng.uniform(250, 450)
    threshold = 75.0       # mm, 7-day upper-catchment rainfall trigger for gate opening
    gain = rng.uniform(26, 42)
    station_factor = rng.uniform(0.85, 1.15)

    for t in range(N_DAYS):
        src_t = t - lag
        driver = basin_rain_7d_avg[src_t] if src_t >= 0 else basin_rain_7d_avg[0]
        excess = max(0.0, driver - threshold)
        managed = baseline + gain * (excess ** 1.25)
        noise = rng.normal(0, 0.06 * max(managed, baseline))
        release[t] = max(50.0, (managed + noise) * station_factor)

    return np.clip(release, 10, 15000)


RESERVOIR = {st["station_id"]: simulate_reservoir_release(STATION_RNGS[i], st)
             for i, st in enumerate(STATIONS)}

# ---------------------------------------------------------------------------
# 7. SOIL MOISTURE (temporal memory + accumulated rainfall)
# ---------------------------------------------------------------------------


def simulate_soil_moisture(rng, station, rainfall, rain_30d):
    sm = np.zeros(N_DAYS)
    sm[0] = np.clip(rng.uniform(25, 45), 10, 97)
    decay = 0.965
    for t in range(1, N_DAYS):
        immediate = 0.12 * rainfall[t]
        accumulated = 0.015 * rain_30d[t]
        noise = rng.normal(0, 1.2)
        sm[t] = decay * sm[t - 1] + immediate + accumulated + noise
        sm[t] = np.clip(sm[t], 10, 97)
    return sm


SOIL_MOISTURE = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    SOIL_MOISTURE[sid] = simulate_soil_moisture(
        STATION_RNGS[i], st, RAINFALL[sid], RAIN_30D[sid]
    )

# ---------------------------------------------------------------------------
# 8. RIVER DISCHARGE (rainfall accumulation + reservoir release + station traits)
# ---------------------------------------------------------------------------


def simulate_discharge(rng, station, rain_7d, rain_30d, reservoir_release):
    disc = np.zeros(N_DAYS)
    baseflow = station["baseflow"]
    scale = station["flood_scale"]
    disc[0] = baseflow * rng.uniform(0.9, 1.2)
    persistence = 0.55  # AR-like smoothing for realistic day-to-day continuity
    for t in range(1, N_DAYS):
        rain_component = (rain_7d[t] / 120.0) + 0.4 * (rain_30d[t] / 400.0)
        reservoir_component = reservoir_release[t] / max(reservoir_release.max(), 1.0)
        drive = baseflow + scale * np.clip(
            0.55 * rain_component + 0.45 * reservoir_component, 0, 1.6
        )
        lognoise = rng.lognormal(mean=0.0, sigma=0.06)
        raw = drive * lognoise
        disc[t] = persistence * disc[t - 1] + (1 - persistence) * raw
    return np.clip(disc, 5, 28000)


DISCHARGE = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    DISCHARGE[sid] = simulate_discharge(
        STATION_RNGS[i], st, RAIN_7D[sid], RAIN_30D[sid], RESERVOIR[sid]
    )

# ---------------------------------------------------------------------------
# 9. WATER LEVEL (station-specific local scale; discharge + rainfall driven)
# ---------------------------------------------------------------------------


def simulate_water_level(rng, station, discharge, rainfall):
    base = station["water_base"]
    amp = station["water_amp"]
    baseflow = station["baseflow"]
    wl = np.zeros(N_DAYS)
    ratio = np.sqrt(np.clip(discharge / max(baseflow, 1e-6), 0, None))
    rain_bump = 0.018 * rainfall
    noise = rng.normal(0, 0.07 * amp, N_DAYS)
    raw = base + amp * (ratio - 1.0) / 5.0 + rain_bump + noise
    # light smoothing only -- kept deliberately low so water_level is not a
    # near-deterministic transform of discharge (avoids single-feature-pair
    # leakage of the flood_event label; verified in qc_checks.py)
    wl[0] = raw[0]
    persistence = 0.62
    for t in range(1, N_DAYS):
        wl[t] = persistence * wl[t - 1] + (1 - persistence) * raw[t]
    return np.clip(wl, max(0.2, base - amp), base + amp * 2.6)


WATER_LEVEL = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    WATER_LEVEL[sid] = simulate_water_level(
        STATION_RNGS[i], st, DISCHARGE[sid], RAINFALL[sid]
    )

WATER_LEVEL_CHANGE = {
    sid: np.concatenate([[0.0], np.diff(WATER_LEVEL[sid])]) for sid in WATER_LEVEL
}

# ---------------------------------------------------------------------------
# 10. HUMIDITY (seasonal + rainfall coupling)
# ---------------------------------------------------------------------------


def simulate_humidity(rng, doy, rainfall):
    monsoon_center = 195.0
    monsoon_width = 60.0
    bump = np.exp(-0.5 * ((doy - monsoon_center) / monsoon_width) ** 2)
    base = 38 + 45 * bump
    rain_effect = np.minimum(rainfall * 0.25, 15)
    noise = rng.normal(0, 3.0, len(doy))
    return np.clip(base + rain_effect + noise, 20, 98)


HUMIDITY = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    HUMIDITY[sid] = simulate_humidity(STATION_RNGS[i], DAY_OF_YEAR, RAINFALL[sid])

# ---------------------------------------------------------------------------
# 11. URBANIZATION DRIFT + IMPERVIOUS SURFACE
# ---------------------------------------------------------------------------


def simulate_urbanization(rng, station):
    years_elapsed = np.arange(N_DAYS) / 365.25
    drift = station["urban_drift_per_year"] * years_elapsed
    noise = rng.normal(0, 0.3, N_DAYS)
    urban = np.clip(station["urban_start"] + drift + noise, 0, 95)
    return urban


URBANIZATION = {}
IMPERVIOUS = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    urban = simulate_urbanization(STATION_RNGS[i], st)
    URBANIZATION[sid] = urban
    ratio = STATION_RNGS[i].uniform(0.6, 0.9)
    noise = STATION_RNGS[i].normal(0, 2.5, N_DAYS)
    IMPERVIOUS[sid] = np.clip(urban * ratio + noise, 0, 100)

# ---------------------------------------------------------------------------
# 12. LAND COVER (station-dependent, small year-over-year transitions)
# ---------------------------------------------------------------------------

LAND_COVER_CATS = ["forest", "agriculture", "urban", "wetland", "barren"]


def simulate_land_cover(rng, station):
    lc = np.empty(N_DAYS, dtype=object)
    current = station["init_land_cover"]
    lc[0] = current
    weights = station["land_cover_weights"]
    for t in range(1, N_DAYS):
        # transition probability is small and only checked once per ~365 days
        if t % 365 == 0 and rng.random() < 0.12:
            cats = list(weights.keys())
            probs = np.array(list(weights.values()))
            probs = probs / probs.sum()
            current = rng.choice(cats, p=probs)
        lc[t] = current
    return lc


LAND_COVER = {}
for i, st in enumerate(STATIONS):
    sid = st["station_id"]
    LAND_COVER[sid] = simulate_land_cover(STATION_RNGS[i], st)

# ---------------------------------------------------------------------------
# 13. ASSEMBLE THE FULL TABLE (predictors only, target added in Section 14)
# ---------------------------------------------------------------------------

frames = []
for st in STATIONS:
    sid = st["station_id"]
    df = pd.DataFrame({
        "station_id": sid,
        "station_name": st["station_name"],
        "date": DATES,
        "rainfall_24h_mm": np.round(RAINFALL[sid], 2),
        "rainfall_7d_mm": np.round(RAIN_7D[sid], 2),
        "rainfall_30d_mm": np.round(RAIN_30D[sid], 2),
        "river_discharge_m3s": np.round(DISCHARGE[sid], 2),
        "water_level_m": np.round(WATER_LEVEL[sid], 3),
        "water_level_change_24h_m": np.round(WATER_LEVEL_CHANGE[sid], 3),
        "soil_moisture_pct": np.round(SOIL_MOISTURE[sid], 2),
        "elevation_m": round(st["elevation_m"], 1),
        "drainage_capacity_index": round(st["drainage_capacity_index"], 3),
        "urbanization_pct": np.round(URBANIZATION[sid], 2),
        "impervious_surface_pct": np.round(IMPERVIOUS[sid], 2),
        "land_cover": LAND_COVER[sid],
        "humidity_pct": np.round(HUMIDITY[sid], 2),
        "upstream_reservoir_release_m3s": np.round(RESERVOIR[sid], 2),
        "distance_to_river_km": round(st["distance_to_river_km"], 2),
        "day_of_year": DAY_OF_YEAR,
    })
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
data["date"] = pd.to_datetime(data["date"])

# ---------------------------------------------------------------------------
# 14. FLOOD_EVENT: latent multivariable probabilistic risk model (NO LEAKAGE)
# ---------------------------------------------------------------------------

# Per-station z-scoring of water_level (internal use only -- never exported).
data["_wl_z"] = data.groupby("station_id")["water_level_m"].transform(
    lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9)
)


def zscore(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)


z_rain24 = zscore(data["rainfall_24h_mm"])
z_rain7 = zscore(data["rainfall_7d_mm"])
z_rain30 = zscore(data["rainfall_30d_mm"])
z_disch = zscore(data["river_discharge_m3s"])
z_wl = data["_wl_z"]
z_wl_chg = zscore(data["water_level_change_24h_m"])
z_soil = zscore(data["soil_moisture_pct"])
z_release = zscore(data["upstream_reservoir_release_m3s"])
z_drainage = zscore(data["drainage_capacity_index"])
z_elev = zscore(data["elevation_m"])
z_urban = zscore(data["urbanization_pct"])
z_imperv = zscore(data["impervious_surface_pct"])

# Interaction terms (mandatory, non-linear, cross-variable).
interact_rain_soil = zscore(data["rainfall_24h_mm"] * data["soil_moisture_pct"])
interact_disch_lowelev = zscore(data["river_discharge_m3s"] * (-data["elevation_m"]))
interact_wlchg_draindeficit = zscore(
    data["water_level_change_24h_m"] * (1.0 - data["drainage_capacity_index"])
)

# Generation weights (internal only -- not exported).
# Weights kept deliberately moderate and distributed across many drivers
# (rather than concentrated on one or two features) precisely so that no
# single raw feature can approach deterministic separation of the label --
# verified in qc_checks.py (per-feature AUC check).
W = dict(
    rain24=0.40, rain7=0.44, rain30=0.26,
    disch=0.30, wl=0.34, wl_chg=0.36, soil=0.36, release=0.32,
    drainage=-0.34, elev=-0.36, urban=0.24, imperv=0.22,
    int_rain_soil=0.24, int_disch_elev=0.22, int_wlchg_drain=0.22,
)

risk_score_base = (
    W["rain24"] * z_rain24 + W["rain7"] * z_rain7 + W["rain30"] * z_rain30
    + W["disch"] * z_disch + W["wl"] * z_wl + W["wl_chg"] * z_wl_chg
    + W["soil"] * z_soil + W["release"] * z_release
    + W["drainage"] * z_drainage + W["elev"] * z_elev
    + W["urban"] * z_urban + W["imperv"] * z_imperv
    + W["int_rain_soil"] * interact_rain_soil
    + W["int_disch_elev"] * interact_disch_lowelev
    + W["int_wlchg_drain"] * interact_wlchg_draindeficit
)

NOISE_SIGMA = 2.3
noise = GLOBAL_RNG.normal(0, NOISE_SIGMA, len(data))


def positive_rate_for_bias(bias, rs, eps):
    p = 1.0 / (1.0 + np.exp(-(rs + eps + bias)))
    return p.mean(), p


# Bisection search on the intercept/bias term to hit the target base rate,
# WITHOUT altering weights, interactions, or noise -- only the sigmoid bias.
lo, hi = -8.0, 4.0
for _ in range(60):
    mid = (lo + hi) / 2
    rate, _ = positive_rate_for_bias(mid, risk_score_base, noise)
    if rate > TARGET_FLOOD_RATE_MID:
        hi = mid
    else:
        lo = mid
bias = (lo + hi) / 2
_, prob = positive_rate_for_bias(bias, risk_score_base, noise)

label_rng = np.random.default_rng(_master_seq.spawn(1)[0])
flood_event = (label_rng.random(len(data)) < prob).astype(int)
data["flood_event"] = flood_event

# Drop internal-only helper column before export.
data = data.drop(columns=["_wl_z"])

# ---------------------------------------------------------------------------
# 15. FINAL CLEANUP / ORDERING
# ---------------------------------------------------------------------------

data = data[FINAL_COLUMNS].sort_values(["station_id", "date"]).reset_index(drop=True)
data["date"] = data["date"].dt.strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# 16. EXPORT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out_path = "flood_dataset.csv"
    data.to_csv(out_path, index=False)
    print(f"Wrote {len(data)} rows x {data.shape[1]} columns to {out_path}")
    print(f"MASTER_SEED = {MASTER_SEED}")
    print(f"flood_event positive rate = {data['flood_event'].mean():.4f}")
