from __future__ import annotations
import json
from langchain_core.tools import tool

@tool
def faq_tool(question: str) -> str:
    """Search agency FAQ (mock). Returns a JSON object with 'answer' and 'source'."""
    answer = "Passport valid for your stay; Schengen visa required for certain nationalities. Confirm with consulate."
    return json.dumps({"answer": answer, "source": "agency_faq.pdf#travel-documents"})
