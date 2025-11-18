from __future__ import annotations
import json
from langchain_core.tools import tool

@tool
def flights_tool(origin: str, dest: str, start_date: str, end_date: str, adults: int = 1) -> str:
    """Search flights (mock). Returns a JSON array of itineraries."""
    payload = [{
        "carrier": "AF", "number": "123",
        "depart_at": f"{start_date}T09:15:00", "arrive_at": f"{start_date}T11:45:00",
        "from": origin, "to": dest,
        "price": {"amount": 180.0, "currency": "EUR"},
        "adults": adults
    }]
    return json.dumps(payload)
