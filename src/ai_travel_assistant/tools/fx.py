from __future__ import annotations
import json
from datetime import datetime
from langchain_core.tools import tool

@tool
def fx_tool(base: str, symbols: list[str]) -> str:
    """Get FX rates (mock). Returns a JSON mapping symbol->rate."""
    payload = {sym: 1.0 for sym in symbols}
    return json.dumps({"base": base, "rates": payload, "at": datetime.utcnow().isoformat(timespec="seconds") + "Z"})
