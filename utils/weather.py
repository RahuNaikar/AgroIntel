"""Live weather and place search from Open-Meteo (free, no key needed)."""

import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
DAILY = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max",
         "weather_code", "uv_index_max", "et0_fao_evapotranspiration", "relative_humidity_2m_mean"]

CITIES = {
    "Bengaluru": (12.9716, 77.5946), "Ahmedabad": (23.0225, 72.5714), "Amritsar": (31.6340, 74.8723),
    "Bhopal": (23.2599, 77.4126), "Chandigarh": (30.7333, 76.7794), "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867), "Jaipur": (26.9124, 75.7873), "Kolkata": (22.5726, 88.3639),
    "Lucknow": (26.8467, 80.9462), "Mumbai": (19.0760, 72.8777), "Nagpur": (21.1458, 79.0882),
    "New Delhi": (28.6139, 77.2090), "Pune": (18.5204, 73.8567),
}


class WeatherError(RuntimeError):
    """Weather could not be loaded; the message is safe to show to users."""


def _get(url, params):
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, timeout=10)
        except requests.RequestException:
            if attempt:
                raise WeatherError("The weather service could not be reached. Try again in a minute.") from None
            continue
        if r.status_code == 429:
            raise WeatherError("The free weather service is busy right now. Try again in a few minutes.")
        if r.ok:
            return r.json()
    raise WeatherError("The weather service had a problem. Try again in a minute.")


def fetch_forecast(lat: float, lon: float) -> list[dict]:
    data = _get(FORECAST_URL, {"latitude": lat, "longitude": lon, "daily": ",".join(DAILY),
                               "timezone": "auto", "forecast_days": 7})
    return parse_forecast(data)


def parse_forecast(data: dict) -> list[dict]:
    daily = data.get("daily") or {}
    if not daily.get("time"):
        raise WeatherError("The weather service sent no forecast for this place.")
    names = dict(zip(DAILY, ["t_max", "t_min", "rain", "wind", "code", "uv", "et0", "humidity"]))
    days = []
    for i, date in enumerate(daily["time"]):
        day = {"date": date}
        for key, short in names.items():
            values = daily.get(key) or []
            day[short] = values[i] if i < len(values) else None
        days.append(day)
    return days


def search_place(name: str) -> list[dict]:
    data = _get(GEOCODE_URL, {"name": name, "count": 5, "language": "en", "countryCode": "IN"})
    return [{"label": ", ".join(x for x in (p["name"], p.get("admin2"), p.get("admin1")) if x),
             "lat": p["latitude"], "lon": p["longitude"]} for p in data.get("results") or []]


def describe(code) -> tuple[str, str]:
    """Icon and words for a WMO weather code."""
    if code is None:
        return "❔", "No data"
    for codes, icon, words in (
        ((0,), "☀️", "Clear"), ((1, 2), "🌤️", "Partly cloudy"), ((3,), "☁️", "Cloudy"),
        ((45, 48), "🌫️", "Fog"), (range(51, 58), "🌦️", "Drizzle"), (range(61, 68), "🌧️", "Rain"),
        (range(71, 78), "❄️", "Snow"), (range(80, 83), "🌧️", "Showers"),
        ((85, 86), "❄️", "Snow showers"), (range(95, 100), "⛈️", "Thunderstorm")):
        if code in codes:
            return icon, words
    return "❔", "Unknown"


def farm_alerts(days: list[dict]) -> list[dict]:
    rules = (
        ("rain", lambda v: v > 30, "serious", "Heavy rain", "{:.0f} mm. Clear drains and delay irrigation and spraying."),
        ("rain", lambda v: 10 < v <= 30, "warning", "Moderate rain", "{:.0f} mm. Reduce irrigation."),
        ("wind", lambda v: v > 40, "warning", "Strong wind", "{:.0f} km/h. Do not spray, and support young plants."),
        ("t_max", lambda v: v > 40, "serious", "Extreme heat", "{:.0f} °C. Irrigate early in the morning."),
        ("t_min", lambda v: v < 4, "serious", "Frost risk", "{:.0f} °C at night. Protect tender crops."),
        ("uv", lambda v: v > 8, "warning", "Very high UV", "UV {:.0f}. Avoid field work from 11 am to 3 pm."),
    )
    return [{"date": d["date"], "level": level, "title": title, "text": text.format(d[key])}
            for d in days for key, test, level, title, text in rules
            if d[key] is not None and test(d[key])]
