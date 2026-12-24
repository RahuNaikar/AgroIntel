import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from utils import weather as w
from utils.leaf_analysis import LeafImageError, analyze_leaf
from utils.market import MarketFileError, monthly_average, read_market_file, summarize
from utils.report import farm_report


def leaf(spots=None, background="white", base=(60, 140, 50), count=8):
    img = Image.new("RGB", (400, 300), background)
    d = ImageDraw.Draw(img)
    d.ellipse((40, 40, 360, 260), fill=base)
    if spots:
        for i in range(count):
            x, y = 110 + (i % 4) * 50, 115 + (i // 4) * 50
            d.ellipse((x, y, x + 30, y + 30), fill=spots)
    return img


@pytest.mark.parametrize("spots,expected", [
    (None, "healthy"), ((110, 70, 40), "brown"), ((30, 25, 25), "brown"), ((225, 110, 20), "rust"), ((240, 240, 238), "white")])
@pytest.mark.parametrize("background", ["white", "black", (150, 150, 150)])
def test_leaf_findings(spots, expected, background):
    assert analyze_leaf(leaf(spots, background))["findings"][0] == expected


def test_yellow_leaf_and_same_answer_every_time():
    img = leaf((215, 200, 40), count=12)
    assert analyze_leaf(img)["findings"][0] == "yellow"
    assert analyze_leaf(img)["shares"] == analyze_leaf(img)["shares"]


@pytest.mark.parametrize("color", ["white", "black", (90, 140, 230), (200, 60, 60), (225, 180, 150)])
def test_photos_without_a_leaf_are_refused(color):
    with pytest.raises(LeafImageError):
        analyze_leaf(Image.new("RGB", (300, 300), color))


@pytest.mark.parametrize("mode", ["RGBA", "L", "P", "CMYK"])
def test_image_modes_do_not_crash(mode):
    try:
        analyze_leaf(leaf().convert(mode))
    except LeafImageError:
        assert mode == "L"


def test_random_noise_does_not_crash():
    noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype="uint8")
    try:
        analyze_leaf(Image.fromarray(noise))
    except LeafImageError:
        pass


def test_market_file_reads_both_date_styles():
    df = read_market_file(io.StringIO('Date,Crop,Price_per_quintal\n05/03/2026,Rice,"2,100"\n2026-04-01,Rice,2200\nbad,Rice,1\n2026-04-02,Rice,-5\n'))
    assert df["date"].tolist() == [pd.Timestamp(2026, 3, 5), pd.Timestamp(2026, 4, 1)]
    assert df["price_per_quintal"].tolist() == [2100, 2200]
    assert summarize(df, "Rice")["Change in 3 months"] is None


@pytest.mark.parametrize("text", ["", "a,b\n1,2\n", "date,crop,price_per_quintal\nx,y,z\n"])
def test_bad_market_files(text):
    with pytest.raises(MarketFileError):
        read_market_file(io.StringIO(text))


def test_yearly_high_uses_only_the_last_year():
    df = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2024-06-01", "2024-12-01"]), "crop": "Rice", "price_per_quintal": [9000, 2000, 2200]})
    s = summarize(df, "Rice")
    assert s["12-month high"] == 2200 and s["Change in 3 months"] == pytest.approx(10)
    assert monthly_average(df, "Rice").idxmax() == "January"


def day(**kw):
    return dict(date="2026-01-01", t_max=30, t_min=18, rain=0, wind=10, code=0, uv=5, et0=4, humidity=60) | kw


def test_alerts():
    assert w.farm_alerts([day()]) == []
    assert [a["title"] for a in w.farm_alerts([day(rain=50, wind=60, t_max=43)])] == ["Heavy rain", "Strong wind", "Extreme heat"]
    assert w.farm_alerts([day(rain=None, uv=None)]) == []


def test_forecast_parsing_and_errors(monkeypatch):
    assert w.parse_forecast({"daily": {"time": ["2026-01-01"], "precipitation_sum": [None]}})[0]["rain"] is None
    with pytest.raises(w.WeatherError):
        w.parse_forecast({})

    def down(*a, **k):
        raise w.requests.ConnectionError
    monkeypatch.setattr(w.requests, "get", down)
    with pytest.raises(w.WeatherError):
        w.fetch_forecast(12, 77)


def test_report_escapes_html():
    fert = {"products": [], "ph_note": "ok"}
    assert "<script>" not in farm_report("<script>x</script>", "Rice", 1, "1 Jan", fert, None, [], [])
