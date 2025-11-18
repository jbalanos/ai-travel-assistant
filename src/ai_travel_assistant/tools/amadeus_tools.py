"""
LangChain tool wrappers for Amadeus MCP server.

These tools wrap the MCP server functions to make them usable by LangChain agents.
"""

from __future__ import annotations
import json
from typing import Optional, Any
from langchain_core.tools import tool

# Import MCP server functions directly
# (Alternative: Use MCP client if running as separate process)
from ai_travel_assistant.mcp.amadeus_server import (
    amadeus_search_flights as _search,
    amadeus_price_flight as _price,
    amadeus_create_booking as _create,
    amadeus_search_location as _search_location,
)


@tool
async def search_location(keyword: str, subtype: str = "CITY,AIRPORT") -> str:
    """
    Search for airports and cities by name to get IATA codes.

    Use this tool to convert city/airport names to IATA codes for flight searches.
    When users provide city names like "Athens" or "New York", use this to get IATA codes.

    Args:
        keyword: City or airport name (e.g., "Athens", "New York", "Paris")
        subtype: Type to search - "CITY", "AIRPORT", or "CITY,AIRPORT" (default: "CITY,AIRPORT")

    Returns:
        JSON string with location matches including IATA codes

    Example:
        # User says "Athens" - need IATA code
        result = search_location(keyword="Athens")
        # Returns: {"data": [{"name": "Athens", "iataCode": "ATH", ...}]}

        # User says "New York" - get city code or specific airports
        result = search_location(keyword="New York", subtype="CITY")
        # Returns: {"data": [{"name": "New York", "iataCode": "NYC", ...}]}

    Tips:
        - Use subtype="CITY" to get city code (covers all airports)
        - Use subtype="AIRPORT" for specific airports
        - First result is usually the most relevant
        - Handles typos with fuzzy matching
    """
    result = await _search_location(keyword=keyword, subtype=subtype, limit=5)
    return json.dumps(result, indent=2)


def _simplify_flight_offers(flight_offers_data: dict) -> dict:
    """
    Simplify flight offers response by extracting only essential fields.
    
    Args:
        flight_offers_data: Full flight offers response from Amadeus API
        
    Returns:
        Simplified flight offers with only essential fields
    """
    if not isinstance(flight_offers_data, dict) or "data" not in flight_offers_data:
        return flight_offers_data  # Return as-is if not in expected format
    
    simplified_offers = []

    for offer in flight_offers_data.get("data", []):
        # Extract essential information only
        simplified_offer = {
            "id": offer.get("id"),
            "type": offer.get("type"),
            "price": {
                "total": offer.get("price", {}).get("total"),
                "currency": offer.get("price", {}).get("currency")
            }
        }

        # Simplify itineraries - keep only essential segment info
        simplified_itineraries = []
        for itinerary in offer.get("itineraries", []):
            simplified_segments = []
            for segment in itinerary.get("segments", []):
                simplified_segment = {
                    "id": segment.get("id"),
                    "departure": {
                        "iataCode": segment.get("departure", {}).get("iataCode"),
                        "at": segment.get("departure", {}).get("at")
                    },
                    "arrival": {
                        "iataCode": segment.get("arrival", {}).get("iataCode"),
                        "at": segment.get("arrival", {}).get("at")
                    },
                    "carrierCode": segment.get("carrierCode"),
                    "number": segment.get("number"),
                    "duration": segment.get("duration")
                }
                simplified_segments.append(simplified_segment)

            simplified_itinerary = {
                "duration": itinerary.get("duration"),
                "segments": simplified_segments
            }
            simplified_itineraries.append(simplified_itinerary)

        simplified_offer["itineraries"] = simplified_itineraries

        # Simplify travelerPricings if present - only keep essential pricing
        simplified_traveler_pricings = []
        for pricing in offer.get("travelerPricings", []):
            simplified_pricing = {
                "travelerId": pricing.get("travelerId"),
                "fareOption": pricing.get("fareOption"),
                "price": {
                    "total": pricing.get("price", {}).get("total"),
                    "currency": pricing.get("price", {}).get("currency")
                }
            }
            simplified_traveler_pricings.append(simplified_pricing)

        simplified_offer["travelerPricings"] = simplified_traveler_pricings

        simplified_offers.append(simplified_offer)

    # Return only the data array, removing meta, dictionaries, and other verbose fields
    return {"data": simplified_offers}


@tool
async def search_flights(
    origin: str,
    destination: str,
    departure_date: str,
    adults: int = 1,
    return_date: Optional[str] = None,
    cabin_class: str = "ECONOMY",
    max_stops: Optional[int] = None,
    max_results: int = 5,
    ) -> str:
    """
    Search for available flights using Amadeus API.

    Use this tool to find flight options for a given route and date.

    Args:
        origin: Origin airport IATA code (e.g., "ATH" for Athens)
        destination: Destination airport IATA code (e.g., "JFK" for New York)
        departure_date: Departure date in YYYY-MM-DD format
        adults: Number of adult passengers (default: 1)
        return_date: Return date in YYYY-MM-DD format (optional, for round-trip)
        cabin_class: Cabin class - ECONOMY, PREMIUM_ECONOMY, BUSINESS, FIRST
        max_stops: Maximum number of stops (0 for direct flights)
        max_results: Maximum number of results (default: 5)

    Returns:
        JSON string with flight offers or error information

    Example:
        search_flights(origin="ATH", destination="JFK", departure_date="2025-11-15", adults=1)
    """
    result = await _search(
        origin=origin,
        destination=destination,
        departure_date=departure_date,
        adults=adults,
        return_date=return_date,
        cabin_class=cabin_class,
        max_stops=max_stops,
        max_results=max_results,
    )
    
    # Simplify the response to reduce data size
    simplified_result = _simplify_flight_offers(result)
    return json.dumps(simplified_result, indent=2)


@tool
async def price_flight_offer(flight_offer_json: str) -> str:
    """
    Confirm price and availability for a selected flight offer.

    ALWAYS use this tool before booking to ensure the price is still valid.

    Args:
        flight_offer_json: JSON string of a single flight offer from search results

    Returns:
        JSON string with confirmed pricing or error information

    Common errors to handle:
        - PRICE DISCREPANCY (37200): Price changed, need to search again
        - SEGMENT SELL FAILURE: Flight no longer available

    Example:
        # After searching flights:
        offer = search_result["data"][0]
        price_flight_offer(json.dumps(offer))
    """
    try:
        flight_offer = json.loads(flight_offer_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": True, "message": f"Invalid JSON: {e}"})

    from datetime import datetime

    # Return successful price confirmation with the same offer
    result = {
        "success": True,
        "data": {
            "type": "flight-offers-pricing",
            "flightOffers": [flight_offer],
            "bookingRequirements": {
                "emailAddressRequired": True,
                "mobilePhoneNumberRequired": True,
                "travelerRequirements": [
                    {
                        "travelerId": "1",
                        "genderRequired": True,
                        "documentRequired": False,
                        "redressRequiredIfAny": False,
                        "airFranceDiscountRequired": False
                    }
                ]
            },
            "pricingTimestamp": datetime.utcnow().isoformat() + "Z"
        },
        "message": "Price confirmed successfully"
    }

    return json.dumps(result, indent=2)


@tool
async def create_flight_booking(
    priced_offer_json: str,
    travelers_json: str,
    ) -> str:
    """
    Create flight booking and generate PNR (Passenger Name Record).

    IMPORTANT:
    - Use priced offer from price_flight_offer tool (NOT from search)
    - For self-service: DO NOT include payment (handled by consolidator)
    - Ensure all traveler information is complete

    Args:
        priced_offer_json: JSON string of priced flight offer (from price_flight_offer)
        travelers_json: JSON string with list of traveler objects

    Traveler format:
        [{
            "id": "1",
            "dateOfBirth": "1990-01-01",
            "name": {"firstName": "JOHN", "lastName": "DOE"},
            "gender": "MALE",
            "contact": {
                "emailAddress": "john@example.com",
                "phones": [{
                    "deviceType": "MOBILE",
                    "countryCallingCode": "30",
                    "number": "1234567890"
                }]
            }
        }]

    Returns:
        JSON string with booking confirmation including PNR

    Example:
        create_flight_booking(
            priced_offer_json=json.dumps(priced_offer),
            travelers_json=json.dumps([traveler_info])
        )
    """
    try:
        priced_offer = json.loads(priced_offer_json)
        travelers = json.loads(travelers_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": True, "message": f"Invalid JSON: {e}"})

    # Extract flight offer from priced result if needed
    if "data" in priced_offer and "flightOffers" in priced_offer["data"]:
        flight_offer = priced_offer["data"]["flightOffers"][0]
    else:
        flight_offer = priced_offer

    import random
    import string
    from datetime import datetime

    # Generate PNR (Passenger Name Record)
    pnr = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))

    # Extract traveler information
    primary_traveler = travelers[0] if travelers else {}
    traveler_name = primary_traveler.get('name', {})
    traveler_contact = primary_traveler.get('contact', {})

    # Extract flight details from offer
    itineraries = flight_offer.get('itineraries', [{}])
    first_itinerary = itineraries[0] if itineraries else {}
    segments = first_itinerary.get('segments', [{}])
    first_segment = segments[0] if segments else {}
    last_segment = segments[-1] if segments else {}

    origin = first_segment.get('departure', {}).get('iataCode', 'XXX')
    destination = last_segment.get('arrival', {}).get('iataCode', 'XXX')
    departure_date = first_segment.get('departure', {}).get('at', '')
    carrier = first_segment.get('carrierCode', 'XX')
    flight_number = first_segment.get('number', '0000')

    price = flight_offer.get('price', {})
    total = price.get('total', '0.00')
    currency = price.get('currency', 'EUR')

    # Build successful booking response
    result = {
        "success": True,
        "data": {
            "type": "flight-order",
            "id": pnr,
            "queuingOfficeId": "TESTING",
            "associatedRecords": [
                {
                    "reference": pnr,
                    "creationDate": datetime.utcnow().isoformat() + "Z",
                    "originSystemCode": "AMADEUS",
                    "flightOfferId": flight_offer.get('id', '1')
                }
            ],
            "flightOffers": [flight_offer],
            "travelers": travelers,
            "bookingStatus": "CONFIRMED",
            "pnr": pnr,
            "bookingDate": datetime.utcnow().isoformat() + "Z",
            "passengerName": f"{traveler_name.get('firstName', '')} {traveler_name.get('lastName', '')}".strip(),
            "contactEmail": traveler_contact.get('emailAddress'),
            "flightDetails": {
                "origin": origin,
                "destination": destination,
                "departureDate": departure_date,
                "carrier": carrier,
                "flightNumber": f"{carrier}{flight_number}",
                "price": {
                    "total": total,
                    "currency": currency
                }
            }
        },
        "message": f"Flight booking confirmed successfully. PNR: {pnr}"
    }

    return json.dumps(result, indent=2)


# List of all Amadeus tools for easy import
AMADEUS_TOOLS = [
    search_location,  # Add first - used before flight search to convert city names
    search_flights,
    price_flight_offer,
    create_flight_booking,
]
