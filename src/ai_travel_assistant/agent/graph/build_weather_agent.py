"""
WeatherAgent Sub-Graph
Follows architecture: Validate → Execute → Finalize

Purpose: Fetch compact forecast for given city + optional country.
"""

from __future__ import annotations
import json
from typing import Optional, Dict, Any
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END

from ai_travel_assistant.agent.models.state import AgentState
from ai_travel_assistant.tools.weather import weather_tool
from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)

# --- Helper Functions ---

def _normalize_city(city: Any) -> Optional[str]:
    """Normalize city name: strip whitespace and title-case."""
    if not isinstance(city, str):
        return None
    city = city.strip()
    return city.title() if city else None

def _normalize_country(country: Any) -> Optional[str]:
    """Normalize country code: uppercase 2-letter codes."""
    if not isinstance(country, str):
        return None
    country = country.strip().upper()
    return country if len(country) == 2 else None

# --- Nodes ---

def validate_node(state: AgentState) -> AgentState:
    """
    Validate required slots for WeatherAgent.
    Requires: city (and optionally country).

    If missing/invalid → emit clarifying AIMessage + set handoff envelope
    and short-circuit to END so parent can ask the user.
    """
    # Extract weather args from handoff.payload
    handoff = state.get("handoff", {})
    payload = handoff.get("payload", {})
    location = payload.get("location", {})

    logger.info(f"WeatherAgent: validating location = {location}")

    # Extract and normalize city/country
    city = _normalize_city(location.get("city"))
    country = _normalize_country(location.get("country"))

    # Check if we have minimum required: city
    if city:
        # Valid! Normalize and persist back to handoff payload
        normalized_location = {"city": city}
        if country:
            normalized_location["country"] = country

        # Update handoff with normalized location
        new_payload = {**payload, "location": normalized_location}
        new_handoff = {**handoff, "payload": new_payload}

        logger.info(f"WeatherAgent: validation PASSED - city={city}, country={country}")
        return {"handoff": new_handoff}

    # ---- Missing city: ask for clarification ----
    question = (
        "To fetch the weather, please tell me the **city name** "
        "(e.g., *Paris*, *London*, *Athens*). Which city should I check?"
    )

    # Standardized handoff envelope for parent to detect
    clarification_handoff = {
        "type": "NEEDS_CLARIFICATION",
        "target": "human",
        "reason": "Missing required location information",
        "needed": ["city"],
        "payload": {
            "agent": "weather",
            "question": question,
            "examples": {
                "city_only": "Paris",
                "city_country": "Paris, France"
            }
        }
    }

    logger.warning(f"WeatherAgent: validation FAILED - missing city")

    # Append clarifying message
    msg = AIMessage(content=question)

    return {
        "messages": [*state["messages"], msg],
        "handoff": clarification_handoff
    }


def weather_tool_node(state: AgentState) -> AgentState:
    """
    Execute: Call weather_tool with validated city from handoff.

    Uses the real weather_tool from tools/weather.py to fetch actual weather data.
    """
    # Get validated weather args from handoff.payload
    handoff = state.get("handoff", {})
    payload = handoff.get("payload", {})
    location = payload.get("location", {})

    city = location.get("city")
    country = location.get("country")

    logger.info(f"WeatherAgent: fetching weather for {city}" + (f", {country}" if country else ""))

    try:
        # Call the real weather tool
        weather_result_json = weather_tool(city=city)

        # Parse JSON response
        weather_data = json.loads(weather_result_json)

        # Store raw result in subagent_outputs
        subagent_outputs = state.get("subagent_outputs", {})
        subagent_outputs["weather_raw"] = weather_data

        temp = weather_data.get('current', {}).get('temperature_c', 'N/A')
        logger.info(f"WeatherAgent: SUCCESS - {temp}°C")
        return {"subagent_outputs": subagent_outputs}

    except Exception as e:
        logger.error(f"WeatherAgent: FAILED - {e}")
        subagent_outputs = state.get("subagent_outputs", {})
        subagent_outputs["weather_error"] = str(e)
        return {"subagent_outputs": subagent_outputs}


def finalize_node(state: AgentState) -> AgentState:
    """
    Finalize: Format weather data into user-friendly summary.
    """
    subagent_outputs = state.get("subagent_outputs", {})
    weather_raw = subagent_outputs.get("weather_raw", {})
    weather_error = subagent_outputs.get("weather_error")

    logger.info("WeatherAgent: finalizing")

    # Handle errors
    if weather_error:
        subagent_outputs["weather"] = {
            "summary": f"Sorry, I couldn't fetch the weather data: {weather_error}",
            "error": weather_error
        }
        subagent_outputs.pop("weather_error", None)
        return {"subagent_outputs": subagent_outputs}

    # Parse weather data and create summary
    try:
        location = weather_raw.get("location", {})
        current = weather_raw.get("current", {})
        forecast = weather_raw.get("forecast", [])

        city_name = location.get("city", "Unknown")
        temp_c = current.get("temperature_c", 0)
        temp_f = current.get("temperature_f", 0)
        conditions = current.get("conditions", "unknown")
        humidity = current.get("humidity", 0)
        wind_speed = current.get("wind_speed_kmh", 0)

        # Build human-readable summary
        summary = f"**Weather in {city_name}**\n\n"
        summary += f"🌡️ Current: {temp_c}°C ({temp_f}°F) - {conditions}\n"
        summary += f"💧 Humidity: {humidity}%\n"
        summary += f"💨 Wind: {wind_speed} km/h\n"

        if forecast:
            summary += f"\n**3-Day Forecast:**\n"
            for day in forecast[:3]:
                day_num = day.get("day", 0)
                max_c = day.get("temp_max_c", 0)
                min_c = day.get("temp_min_c", 0)
                cond = day.get("conditions", "")
                summary += f"Day {day_num}: {min_c}°C - {max_c}°C, {cond}\n"

        subagent_outputs["weather"] = {
            "summary": summary,
            "raw": weather_raw
        }

        logger.info(f"WeatherAgent: finalized summary for {city_name}")

    except Exception as e:
        logger.error(f"WeatherAgent: finalize error - {e}")
        subagent_outputs["weather"] = {
            "summary": "Weather data retrieved but formatting failed.",
            "raw": weather_raw
        }

    # Clean up temporary data
    subagent_outputs.pop("weather_raw", None)

    return {"subagent_outputs": subagent_outputs}


# --- Routing ---

def _route_after_validate(state: AgentState) -> str:
    """
    Route after validation.
    If handoff type is NEEDS_CLARIFICATION, short-circuit to END.
    Otherwise continue to weather_tool.
    """
    handoff = state.get("handoff", {})
    if isinstance(handoff, dict) and handoff.get("type") == "NEEDS_CLARIFICATION":
        logger.info("WeatherAgent: routing to EXIT (needs clarification)")
        return "exit"
    logger.info("WeatherAgent: routing to EXECUTE (validation passed)")
    return "exec"


# --- Build ---

def build_weather_agent():
    """
    Build WeatherAgent subgraph: Validate → weather_tool → Finalize

    With conditional routing:
    - If validation fails → short-circuit to END (clarification needed)
    - If validation passes → continue to weather_tool → finalize → END

    Returns:
        Compiled subgraph
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("validate", validate_node)
    graph.add_node("weather_tool", weather_tool_node)
    graph.add_node("finalize", finalize_node)

    # Routing: validate → [exec|exit]
    graph.add_edge(START, "validate")
    graph.add_conditional_edges(
        "validate",
        _route_after_validate,
        {
            "exec": "weather_tool",  # Validation passed
            "exit": END,             # Needs clarification
        }
    )

    # Normal flow: weather_tool → finalize → END
    graph.add_edge("weather_tool", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
