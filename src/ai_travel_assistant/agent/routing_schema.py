"""Structured output schema for controller routing decisions."""

from typing import Dict, Any, List, Literal
from pydantic import BaseModel, Field, ConfigDict


class ControllerDecision(BaseModel):
    """
    Controller routing decision - determines which sub-agent should handle the request.

    The controller is tool-less and only routes to specialist sub-agents or the finalizer.
    """
    model_config = ConfigDict(extra="forbid")

    target_agent: Literal["weather", "faq", "flight", "finalizer"] = Field(
        description="The sub-agent to route to. 'weather' for weather queries, 'faq' for general travel info, "
                    "'flight' for flight booking, 'finalizer' when ready to respond or no action needed."
    )

    args: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments to pass to the sub-agent. Examples: {'city': 'Athens'}, "
                    "{'origin': 'ATH', 'destination': 'CDG', 'date': '2025-11-10'}. "
                    "Empty dict if no specific args needed."
    )

    missing_fields: List[str] = Field(
        default_factory=list,
        description="List of fields that are missing but needed for the sub-agent to execute. "
                    "Examples: ['date_range'], ['destination'], ['origin', 'date']. "
                    "Empty list if all required fields are present."
    )

    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score for this routing decision (0.0 to 1.0). "
                    "1.0 means completely confident, lower values indicate uncertainty. "
                    "Use for telemetry and decision quality tracking."
    )

    reasoning: str = Field(
        default="",
        description="Brief explanation of why this routing decision was made. "
                    "Helps with debugging, observability, and understanding controller behavior."
    )
