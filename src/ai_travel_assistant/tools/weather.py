from __future__ import annotations
import json
from typing import Optional, Dict, Any
from datetime import datetime
import openmeteo_requests
import requests_cache
from retry_requests import retry
import httpx
from langchain_core.tools import tool

from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)

# Setup Open-Meteo client with cache and retry
_cache_session = requests_cache.CachedSession('.cache/openmeteo', expire_after=3600)
_retry_session = retry(_cache_session, retries=5, backoff_factor=0.2)
_openmeteo = openmeteo_requests.Client(session=_retry_session)


def _geocode_location(city: str, country_code: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Get coordinates for a city using Open-Meteo Geocoding API.

    Args:
        city: City name
        country_code: Optional ISO 3166 country code

    Returns:
        Dict with location info or None if not found
    """
    try:
        url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        }

        if country_code:
            params["country_code"] = country_code.upper()

        with httpx.Client() as client:
            response = client.get(url, params=params, timeout=10.0)
            response.raise_for_status()
            data = response.json()

        if not data.get("results"):
            logger.warning(f"No geocoding results for {city}")
            return None

        location = data["results"][0]
        logger.info(f"Geocoded {city} to {location['latitude']}, {location['longitude']}")
        return location

    except Exception as e:
        logger.error(f"Geocoding error for {city}: {e}")
        return None


def _get_weather_code_description(code: int) -> str:
    """Map WMO weather codes to human-readable descriptions."""
    weather_codes = {
        0: "clear sky",
        1: "mainly clear",
        2: "partly cloudy",
        3: "overcast",
        45: "fog",
        48: "depositing rime fog",
        51: "light drizzle",
        53: "moderate drizzle",
        55: "dense drizzle",
        61: "slight rain",
        63: "moderate rain",
        65: "heavy rain",
        71: "slight snow",
        73: "moderate snow",
        75: "heavy snow",
        77: "snow grains",
        80: "slight rain showers",
        81: "moderate rain showers",
        82: "violent rain showers",
        85: "slight snow showers",
        86: "heavy snow showers",
        95: "thunderstorm",
        96: "thunderstorm with slight hail",
        99: "thunderstorm with heavy hail"
    }
    return weather_codes.get(code, f"unknown ({code})")



def weather_tool(city: str, country_code: Optional[str] = None) -> str:
    """
    Get current weather and forecast for a city using Open-Meteo API.

    Args:
        city: City name (e.g., "Paris", "New York")
        country_code: Optional ISO 3166 country code (e.g., "FR", "US")

    Returns:
        JSON string with current weather and forecast information.
    """
    # Step 1: Geocode the city to get coordinates
    location = _geocode_location(city, country_code)

    if not location:
        return json.dumps({
            "error": f"Could not find location for {city}",
            "suggestion": "Try providing a country code or check the city name"
        })

    # Step 2: Get weather data using coordinates
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": ["temperature_2m", "relative_humidity_2m", "weather_code",
                       "wind_speed_10m", "wind_direction_10m"],
            "daily": ["temperature_2m_max", "temperature_2m_min", "weather_code"],
            "timezone": location.get("timezone", "UTC"),
            "forecast_days": 3
        }

        responses = _openmeteo.weather_api(url, params=params)
        response = responses[0]

        # Extract current weather
        current = response.Current()
        current_temp = current.Variables(0).Value()
        current_humidity = current.Variables(1).Value()
        current_weather_code = int(current.Variables(2).Value())
        current_wind_speed = current.Variables(3).Value()
        current_wind_direction = current.Variables(4).Value()

        # Extract daily forecast
        daily = response.Daily()
        daily_max_temps = daily.Variables(0).ValuesAsNumpy()
        daily_min_temps = daily.Variables(1).ValuesAsNumpy()
        daily_weather_codes = daily.Variables(2).ValuesAsNumpy()

        # Build result
        result = {
            "location": {
                "city": location["name"],
                "country": location.get("country", "Unknown"),
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "timezone": location.get("timezone", "UTC"),
                "elevation": location.get("elevation", 0)
            },
            "current": {
                "temperature_c": round(current_temp, 1),
                "temperature_f": round(current_temp * 9/5 + 32, 1),
                "humidity": int(current_humidity),
                "conditions": _get_weather_code_description(current_weather_code),
                "wind_speed_kmh": round(current_wind_speed, 1),
                "wind_direction": int(current_wind_direction),
                "timestamp": datetime.utcnow().isoformat()
            },
            "forecast": [
                {
                    "day": i,
                    "temp_max_c": round(float(daily_max_temps[i]), 1),
                    "temp_min_c": round(float(daily_min_temps[i]), 1),
                    "conditions": _get_weather_code_description(int(daily_weather_codes[i]))
                }
                for i in range(min(3, len(daily_max_temps)))
            ]
        }

        logger.info(f"Weather fetched for {city}: {result['current']['temperature_c']}°C, "
                   f"{result['current']['conditions']}")
        return json.dumps(result)

    except Exception as e:
        logger.error(f"Weather API error for {city}: {e}")
        return json.dumps({
            "error": f"Failed to fetch weather for {city}",
            "details": str(e)
        })
