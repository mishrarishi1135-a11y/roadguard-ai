import requests


def get_live_weather(city: str) -> dict:
    """Fetch live weather for any city using free Open-Meteo API (no key required)."""
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
    geo_res = requests.get(geo_url, timeout=10).json()

    if "results" not in geo_res or not geo_res["results"]:
        return {"error": f"City '{city}' not found"}

    lat = geo_res["results"][0]["latitude"]
    lon = geo_res["results"][0]["longitude"]
    resolved_name = geo_res["results"][0]["name"]

    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&current=temperature_2m,precipitation,weather_code,is_day"
    )
    w_res = requests.get(weather_url, timeout=10).json().get("current", {})

    code = w_res.get("weather_code", 0)
    if code in (61, 63, 65, 80, 81, 82, 95, 96, 99):
        weather_label = "rainy"
    elif code in (45, 48):
        weather_label = "foggy"
    else:
        weather_label = "clear"

    return {
        "city": resolved_name,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": w_res.get("temperature_2m"),
        "precipitation_mm": w_res.get("precipitation"),
        "weather": weather_label,
        "lighting": "daylight" if w_res.get("is_day", 1) == 1 else "night",
    }