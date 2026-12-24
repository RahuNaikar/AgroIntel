"""All calculations, with no user interface. Used by both the app and the API."""

import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from utils.crops import CROP_PROFILES, FERTILIZER_DOSE, IRRIGATION_METHODS, SOIL_WATER, STAGES, WATER_PROFILES, YIELD_PROFILES
from utils.training import CROP_FEATURES, RANGE_OFFSET, YIELD_FEATURES, train_all

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "agrointel_models.joblib"

LIMITS = {
    "N": (0, 140), "P": (0, 160), "K": (0, 160), "temperature": (0, 50),
    "humidity": (5, 100), "ph": (3.5, 9.5), "rainfall": (5, 350),
}
YIELD_LIMITS = {"rainfall_mm": (200, 2000), "temperature": (12, 42), "fertilizer_kg": (0, 400), "area_ha": (0.1, 1000)}
SOIL_TEST_LIMITS = {"nitrogen": (0, 1000), "phosphorus": (0, 200), "potassium": (0, 1500), "ph": (3.5, 10), "area_ha": (0.1, 1000)}
# Indian soil-test ratings, kg/ha of available nutrient: (low below, high above).
SOIL_RATINGS = {"nitrogen": (280, 560), "phosphorus": (10, 25), "potassium": (110, 280)}
BAG_KG = {"Urea": 45, "DAP": 50, "SSP": 50, "MOP": 50}


class InputError(ValueError):
    """The caller sent a missing or impossible value."""


def number(name, value, low, high) -> float:
    if isinstance(value, bool) or value is None:
        raise InputError(f"'{name}' must be a number.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise InputError(f"'{name}' must be a number.") from None
    if not low <= value <= high:  # also rejects NaN
        raise InputError(f"'{name}' must be between {low} and {high}.")
    return value


def choice(name, value, options) -> str:
    if value not in list(options):
        raise InputError(f"'{name}' must be one of: {', '.join(options)}.")
    return value


@lru_cache(maxsize=1)
def load_models() -> dict:
    """Load the saved models, or retrain if they do not fit this scikit-learn."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = joblib.load(MODEL_PATH)
        if bundle["sklearn"] == sklearn.__version__:
            return bundle
    except Exception:  # missing file or a pickle from another version
        pass
    return train_all()


def recommend_crop(top: int = 5, **values) -> list[dict]:
    row = {f: number(f, values.get(f), *LIMITS[f]) for f in CROP_FEATURES}
    model = load_models()["crop"]
    proba = model.predict_proba(pd.DataFrame([row], columns=CROP_FEATURES))[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda x: -x[1])[:top]
    return [{"crop": str(c), "probability": round(float(p), 4), "checks": crop_fit(str(c), row)} for c, p in ranked]


def crop_fit(crop: str, row: dict) -> list[dict]:
    """Compare the inputs with the crop's preferred ranges, to explain a result."""
    keys = {"N": "N", "P": "P", "K": "K", "temperature": "T", "humidity": "H", "ph": "ph", "rainfall": "R"}
    out = []
    for name, key in keys.items():
        low, high = CROP_PROFILES[crop][key]
        value = row[name]
        out.append({"factor": name, "value": value, "low": low, "high": high,
                    "status": "Low" if value < low else "High" if value > high else "OK"})
    return out


def _yield_inputs(values):
    row = {"crop": choice("crop", values.get("crop"), YIELD_PROFILES)}
    for f in YIELD_FEATURES[1:]:
        row[f] = number(f, values.get(f), *YIELD_LIMITS[f])
    return row


def predict_yield(area_ha=1.0, **values) -> dict:
    row = _yield_inputs(values)
    area = number("area_ha", area_ha, *YIELD_LIMITS["area_ha"])
    frame = pd.DataFrame([row], columns=YIELD_FEATURES)
    scale = YIELD_PROFILES[row["crop"]]["max"]
    fitted = load_models()["yield"]
    share = max(0.0, float(fitted["model"].predict(frame)[0]))
    low, high = (max(0.0, share + q * (share + RANGE_OFFSET)) * scale for q in fitted["spread"])
    mid = share * scale
    return {"yield_t_ha": round(mid, 2), "low_t_ha": round(low, 2), "high_t_ha": round(high, 2),
            "total_t": round(mid * area, 1)}


def fertilizer_curve(**values) -> pd.DataFrame:
    row = _yield_inputs(values)
    frame = pd.DataFrame([{**row, "fertilizer_kg": f} for f in range(0, 401, 20)], columns=YIELD_FEATURES)
    pred = load_models()["yield"]["model"].predict(frame) * YIELD_PROFILES[row["crop"]]["max"]
    return pd.DataFrame({"fertilizer_kg": frame["fertilizer_kg"], "yield_t_ha": pred.clip(0).round(3)})


def fertilizer_plan(crop, nitrogen, phosphorus, potassium, ph=6.5, area_ha=1.0) -> dict:
    """Turn soil-test values into a dose and a shopping list.

    The general dose is raised 25% for a low soil rating and cut 25% for a high one.
    """
    choice("crop", crop, FERTILIZER_DOSE)
    soil = {k: number(k, v, *SOIL_TEST_LIMITS[k]) for k, v in
            (("nitrogen", nitrogen), ("phosphorus", phosphorus), ("potassium", potassium))}
    ph = number("ph", ph, *SOIL_TEST_LIMITS["ph"])
    area = number("area_ha", area_ha, *SOIL_TEST_LIMITS["area_ha"])

    ratings, dose = {}, {}
    for (nutrient, value), base, label in zip(soil.items(), FERTILIZER_DOSE[crop], ("N", "P2O5", "K2O")):
        low, high = SOIL_RATINGS[nutrient]
        ratings[nutrient] = "Low" if value < low else "High" if value > high else "Medium"
        dose[label] = round(base * {"Low": 1.25, "Medium": 1.0, "High": 0.75}[ratings[nutrient]], 1)

    # DAP is 18% N and 46% P2O5. Use it for P, but never beyond the N dose.
    dap = min(dose["P2O5"] / 0.46, dose["N"] / 0.18)
    ssp = max(0.0, dose["P2O5"] - dap * 0.46) / 0.16
    urea = max(0.0, dose["N"] - dap * 0.18) / 0.46
    mop = dose["K2O"] / 0.60
    products = []
    for name, kg in (("Urea", urea), ("DAP", dap), ("SSP", ssp), ("MOP", mop)):
        if kg >= 0.5:
            products.append({"product": name, "kg_per_ha": round(kg, 1), "total_kg": round(kg * area, 1),
                             "bags": round(kg * area / BAG_KG[name], 1), "bag_kg": BAG_KG[name]})
    if ph < 5.5:
        ph_note = "Soil is acidic. Ask your agriculture office about liming before sowing."
    elif ph > 8.5:
        ph_note = "Soil is strongly alkaline. Ask your agriculture office about gypsum."
    else:
        ph_note = "Soil pH is in a workable range for most crops."
    return {"crop": crop, "ratings": ratings, "dose_kg_ha": dose, "products": products, "ph_note": ph_note}


def irrigation_plan(crop, stage, soil, moisture, et0, rain, area_ha=1.0, method="Drip") -> dict:
    """Daily soil-water balance for the coming days (FAO-56 approach).

    moisture: % of plant-available water left in the root zone now.
    et0, rain: equal-length daily lists in mm.
    """
    p = WATER_PROFILES[choice("crop", crop, WATER_PROFILES)]
    s = STAGES[choice("stage", stage, STAGES)]
    capacity_per_m = SOIL_WATER[choice("soil", soil, SOIL_WATER)]
    efficiency = IRRIGATION_METHODS[choice("method", method, IRRIGATION_METHODS)]
    moisture = number("moisture", moisture, 0, 100)
    area = number("area_ha", area_ha, 0.1, 1000)
    if not isinstance(et0, (list, tuple)) or not isinstance(rain, (list, tuple)) or not et0 or len(et0) != len(rain) or len(et0) > 16:
        raise InputError("'et0' and 'rain' must be lists of the same length (1 to 16 days).")
    et0 = [number("et0", v, 0, 20) for v in et0]
    rain = [number("rain", v, 0, 1000) for v in rain]

    kc_ini, kc_mid, kc_end = p["kc"]
    kc = dict(zip(STAGES, (kc_ini, (kc_ini + kc_mid) / 2, kc_mid, kc_end)))[stage]
    capacity = capacity_per_m * p["root"] * s["root"]
    allowed = p["p"] * capacity
    deficit = (1 - moisture / 100) * capacity

    days = []
    for e, r in zip(et0, rain):
        use, useful_rain = kc * e, 0.8 * r
        expected = min(capacity, max(0.0, deficit + use - useful_rain))
        net = expected if expected >= allowed else 0.0
        deficit = expected - net
        gross = net / efficiency
        days.append({"crop_use_mm": round(use, 1), "useful_rain_mm": round(useful_rain, 1),
                     "irrigate_mm": round(gross, 1), "litres": round(gross * area * 10_000),
                     "deficit_mm": round(deficit, 1)})
    return {"kc": round(kc, 2), "root_zone_capacity_mm": round(capacity, 1), "allowed_deficit_mm": round(allowed, 1),
            "days": days, "total_mm": round(sum(d["irrigate_mm"] for d in days), 1),
            "total_litres": sum(d["litres"] for d in days)}
