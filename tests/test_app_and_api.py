import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from backend.flask_api import app
from utils import weather

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "views").glob("*.py"))


@pytest.fixture(autouse=True)
def fake_weather(monkeypatch):
    day = dict(t_max=41, t_min=20, rain=12, wind=12, code=61, uv=9, et0=5, humidity=60)
    monkeypatch.setattr(weather, "fetch_forecast", lambda lat, lon: [dict(day, date=f"2026-01-0{i}") for i in range(1, 8)])


def run(path):
    # Entry point first, so pages run inside the real navigation.
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    if path.name != "0_Home.py":
        at.switch_page(f"views/{path.name}").run()
    return at


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page_and_every_option(path):
    at = run(path)
    assert not at.exception and not at.error
    for i in range(len(at.selectbox)):
        for option in at.selectbox[i].options:
            if "Search for another" in option:
                continue
            at.selectbox[i].select_index(at.selectbox[i].options.index(option)).run()
            assert not at.exception, (path.name, option)
    for i in range(len(at.slider)):
        for value in (at.slider[i].min, at.slider[i].max):
            at.slider[i].set_value(value).run()
            assert not at.exception, (path.name, at.slider[i].label)
    for i in range(len(at.number_input)):
        for value in (at.number_input[i].min, at.number_input[i].max):
            at.number_input[i].set_value(value).run()
            assert not at.exception, (path.name, at.number_input[i].label)


@pytest.mark.parametrize("name", ["5_Weather_Forecast.py", "7_Irrigation_Advisor.py", "9_Farm_Plan.py"])
def test_pages_survive_a_weather_outage(monkeypatch, name):
    from utils import ui

    def down(lat, lon):
        raise weather.WeatherError("Weather is down.")
    ui.forecast.clear()
    monkeypatch.setattr(weather, "fetch_forecast", down)
    at = run(ROOT / "views" / name)
    assert not at.exception and at.warning[0].value == "Weather is down."


def test_leaf_upload():
    at = run(ROOT / "views" / "3_Leaf_Health_Check.py")
    img, buf = Image.new("RGB", (300, 200), "white"), io.BytesIO()
    ImageDraw.Draw(img).ellipse((20, 20, 280, 180), fill=(60, 140, 50))
    img.save(buf, "PNG")
    at.file_uploader[0].upload("leaf.png", buf.getvalue(), "image/png").run()
    assert not at.exception and at.metric[0].value == "100%"
    at.file_uploader[0].upload("leaf.png", b"not an image", "image/png").run()
    assert not at.exception and at.error


CROP = dict(N=80, P=50, K=40, temperature=27, humidity=80, ph=6.3, rainfall=225)
GOOD = {
    "/predict/crop": CROP,
    "/predict/yield": dict(crop="Rice", rainfall_mm=1200, temperature=28, fertilizer_kg=200, area_ha=2),
    "/plan/fertilizer": dict(crop="Rice", nitrogen=240, phosphorus=15, potassium=200),
    "/plan/irrigation": dict(crop="Tomato", stage="Initial (just sown)", soil="Loamy", moisture=50, et0=[5, 5], rain=[0, 3]),
}


@pytest.mark.parametrize("url", GOOD)
def test_api(url):
    client = app.test_client()
    assert client.post(url, json=GOOD[url]).status_code == 200
    first = next(iter(GOOD[url]))
    missing = client.post(url, json={k: v for k, v in GOOD[url].items() if k != first})
    assert missing.status_code == 400 and first in missing.json["error"]
    assert client.post(url, json={**GOOD[url], first: "nonsense"}).status_code == 400
    assert client.post(url, data="not json").status_code == 400
    assert client.post(url, json=[1]).status_code == 400
    assert client.get(url).status_code == 405


def test_api_basics():
    client = app.test_client()
    assert client.get("/health").json == {"status": "ok"}
    assert len(client.get("/").json["endpoints"]) == 5
    assert client.get("/nope").status_code == 404 and "error" in client.get("/nope").json
