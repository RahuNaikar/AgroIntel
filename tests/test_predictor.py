import pytest

from utils import predictor as p
from utils.crops import CROP_PROFILES, FERTILIZER_DOSE, IRRIGATION_METHODS, SOIL_WATER, STAGES, WATER_PROFILES, YIELD_PROFILES

RICE = dict(N=80, P=50, K=40, temperature=27, humidity=80, ph=6.3, rainfall=225)
MID = "Mid-season (flowering, fruiting)"


def test_crop_ranking():
    result = p.recommend_crop(**RICE)
    assert result[0]["crop"] == "Rice" and len(result) == 5
    assert [r["probability"] for r in result] == sorted((r["probability"] for r in result), reverse=True)
    assert all(c["status"] == "OK" for c in result[0]["checks"])


def test_every_crop_is_in_the_top_three_at_its_ideal_point():
    for crop, r in CROP_PROFILES.items():
        mid = {k: sum(r[s]) / 2 for k, s in zip(p.CROP_FEATURES, ("N", "P", "K", "T", "H", "ph", "R"))}
        assert crop in [x["crop"] for x in p.recommend_crop(top=3, **mid)], crop


@pytest.mark.parametrize("bad", [None, "abc", True, float("nan"), float("inf"), -1, 9999])
def test_bad_numbers_are_rejected(bad):
    with pytest.raises(p.InputError):
        p.recommend_crop(**{**RICE, "N": bad})


@pytest.mark.parametrize("crop", YIELD_PROFILES)
def test_yield_is_close_to_the_simulation_and_ordered(crop):
    from utils.training import true_yield
    v = YIELD_PROFILES[crop]
    r = p.predict_yield(crop=crop, rainfall_mm=v["rain"], temperature=v["temp"], fertilizer_kg=200, area_ha=2)
    assert r["low_t_ha"] < r["yield_t_ha"] < r["high_t_ha"]
    assert r["yield_t_ha"] == pytest.approx(true_yield(crop, v["rain"], v["temp"], 200), rel=0.15)
    curve = p.fertilizer_curve(crop=crop, rainfall_mm=v["rain"], temperature=v["temp"], fertilizer_kg=0)["yield_t_ha"]
    assert curve.is_monotonic_increasing
    assert r["total_t"] == pytest.approx(r["yield_t_ha"] * 2, abs=0.1)


@pytest.mark.parametrize("crop", FERTILIZER_DOSE)
@pytest.mark.parametrize("soil", [(100, 5, 50), (400, 15, 200), (800, 50, 600)])
def test_products_supply_exactly_the_dose(crop, soil):
    plan = p.fertilizer_plan(crop, *soil)
    kg = {x["product"]: x["kg_per_ha"] for x in plan["products"]}
    get = lambda n: kg.get(n, 0)  # noqa: E731
    assert get("Urea") * 0.46 + get("DAP") * 0.18 == pytest.approx(plan["dose_kg_ha"]["N"], abs=0.3)
    assert get("DAP") * 0.46 + get("SSP") * 0.16 == pytest.approx(plan["dose_kg_ha"]["P2O5"], abs=0.3)
    assert get("MOP") * 0.60 == pytest.approx(plan["dose_kg_ha"]["K2O"], abs=0.3)


def test_poor_soil_gets_more_than_rich_soil():
    low, high = p.fertilizer_plan("Rice", 100, 5, 50), p.fertilizer_plan("Rice", 800, 50, 600)
    assert low["dose_kg_ha"] == {"N": 150, "P2O5": 75, "K2O": 50}
    assert high["dose_kg_ha"] == {"N": 90, "P2O5": 45, "K2O": 30}


def irrigate(**kw):
    args = dict(crop="Tomato", stage=MID, soil="Loamy", moisture=60, et0=[5] * 7, rain=[0] * 7) | kw
    return p.irrigation_plan(**args)


def test_irrigation_water_balance():
    dry, wet, rainy = irrigate(moisture=20), irrigate(moisture=100), irrigate(moisture=20, rain=[200] * 7)
    assert dry["days"][0]["irrigate_mm"] > 0
    assert wet["days"][0]["irrigate_mm"] == 0
    assert rainy["total_mm"] == 0
    assert irrigate(method="Surface / flood")["total_mm"] > irrigate(method="Drip")["total_mm"]
    assert irrigate(area_ha=2)["total_litres"] == pytest.approx(2 * irrigate()["total_litres"], abs=10)


def test_irrigation_never_exceeds_the_allowed_shortage():
    for crop in WATER_PROFILES:
        for stage in STAGES:
            for soil in SOIL_WATER:
                for method in IRRIGATION_METHODS:
                    r = irrigate(crop=crop, stage=stage, soil=soil, method=method, moisture=0, et0=[9] * 7)
                    assert all(0 <= d["deficit_mm"] <= r["allowed_deficit_mm"] + 0.1 for d in r["days"])


@pytest.mark.parametrize("bad", [dict(et0=[]), dict(et0=[5]), dict(et0="5555555"), dict(crop="Mars"), dict(rain=[None] * 7)])
def test_irrigation_rejects_bad_input(bad):
    with pytest.raises(p.InputError):
        irrigate(**bad)


def test_models_retrain_when_the_file_is_unusable(monkeypatch, tmp_path):
    broken = tmp_path / "m.joblib"
    broken.write_bytes(b"not a model")
    monkeypatch.setattr(p, "MODEL_PATH", broken)
    p.load_models.cache_clear()
    try:
        assert p.recommend_crop(**RICE)[0]["crop"] == "Rice"
    finally:
        p.load_models.cache_clear()


def test_saved_models_match_requirements():
    import joblib
    assert f"scikit-learn=={joblib.load(p.MODEL_PATH)['sklearn']}\n" in open(p.MODEL_PATH.parent.parent / "requirements.txt", encoding="utf-8").read()
