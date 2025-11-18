"""
Amadeus Flight Booking MCP Server using FastMCP.

Provides three tools for the complete flight booking flow:
1. amadeus_search_flights - Search for available flights
2. amadeus_price_flight - Confirm price and availability
3. amadeus_create_booking - Create flight booking (PNR)

Run with: fastmcp run ai_travel_assistant.mcp.amadeus_server:mcp
"""

import os
import httpx
import typing
from typing import Optional, Any
from datetime import datetime, timedelta
from fastmcp import FastMCP

from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)

# Initialize FastMCP server
mcp = FastMCP("amadeus-flight-booking")

# Amadeus API configuration
AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY", "")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET", "")
AMADEUS_BASE_URL = os.getenv("AMADEUS_BASE_URL", "https://test.api.amadeus.com")

# Token cache (simple in-memory cache)
_token_cache: dict[str, Any] = {}


async def get_amadeus_token() -> str:
    """
    Get Amadeus API access token.
    Implements caching to avoid unnecessary token requests.

    Returns:
        Access token string

    Raises:
        ValueError: If API credentials are not configured
        httpx.HTTPError: If token request fails
    """
    if not AMADEUS_API_KEY or not AMADEUS_API_SECRET:
        raise ValueError(
            "Amadeus API credentials not configured. "
            "Set AMADEUS_API_KEY and AMADEUS_API_SECRET environment variables."
        )

    # Check cache
    now = datetime.now()
    if _token_cache.get("token") and _token_cache.get("expires_at", now) > now:
        logger.info("Using cached Amadeus token")
        return _token_cache["token"]

    # Request new token
    logger.info("Requesting new Amadeus access token")
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{AMADEUS_BASE_URL}/v1/security/oauth2/token",
            data={
                "grant_type": "client_credentials",
                "client_id": AMADEUS_API_KEY,
                "client_secret": AMADEUS_API_SECRET,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        response.raise_for_status()
        data = response.json()

        # Cache token (expires in ~30 min, we cache for 25 min to be safe)
        token = data["access_token"]
        expires_in = data.get("expires_in", 1799)  # Default ~30 min
        _token_cache["token"] = token
        _token_cache["expires_at"] = now + timedelta(seconds=expires_in - 300)

        logger.info("Amadeus token obtained successfully")
        return token


# @mcp.tool()  # Commented out - using direct function calls for now
async def amadeus_search_flights(
    origin: str,
    destination: str,
    departure_date: str,
    adults: int = 1,
    return_date: Optional[str] = None,
    cabin_class: str = "ECONOMY",
    max_stops: Optional[int] = None,
    max_results: int = 5,
    currency: str = "EUR",
) -> dict:
    """
    Search for available flights using Amadeus Flight Offers Search API.

    Args:
        origin: Origin airport IATA code (e.g., "ATH")
        destination: Destination airport IATA code (e.g., "JFK")
        departure_date: Departure date in YYYY-MM-DD format
        adults: Number of adult passengers (default: 1)
        return_date: Return date in YYYY-MM-DD format (optional, for round-trip)
        cabin_class: Cabin class - "ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST" (default: "ECONOMY")
        max_stops: Maximum number of stops (0 for direct flights, optional)
        max_results: Maximum number of results to return (default: 5, max: 250)
        currency: Currency code for prices (default: "EUR")

    Returns:
        Dictionary containing:
        - data: List of flight offers
        - meta: Metadata about the search
        - dictionaries: Reference data (aircraft, carriers, etc.)

    Example:
        >>> await amadeus_search_flights(
        ...     origin="ATH",
        ...     destination="JFK",
        ...     departure_date="2025-11-15",
        ...     adults=1,
        ...     return_date="2025-11-20"
        ... )
    """
    try:
        token = await get_amadeus_token()

        # Build request parameters
        params: dict[str, Any] = {
            "originLocationCode": origin.upper(),
            "destinationLocationCode": destination.upper(),
            "departureDate": departure_date,
            "adults": adults,
            "max": min(max_results, 250),
            "currencyCode": currency,
            "travelClass": cabin_class.upper(),
        }

        if return_date:
            params["returnDate"] = return_date

        if max_stops is not None:
            params["maxStops"] = max_stops

        logger.info(
            f"Searching flights: {origin} → {destination} on {departure_date} "
            f"({adults} adults, cabin: {cabin_class})"
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{AMADEUS_BASE_URL}/v2/shopping/flight-offers",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            data = response.json()

            num_offers = len(data.get("data", []))
            logger.info(f"Found {num_offers} flight offers")

            return data

    except httpx.HTTPStatusError as e:
        logger.error(f"Amadeus API error: {e.response.status_code} - {e.response.text}")
        return {
            "error": True,
            "status_code": e.response.status_code,
            "message": e.response.text,
        }
    except Exception as e:
        logger.error(f"Flight search failed: {e}")
        return {"error": True, "message": str(e)}


# @mcp.tool()  # Commented out - using direct function calls for now
async def amadeus_price_flight(flight_offer: dict) -> dict:
    """
    Confirm price and availability for a selected flight offer.

    This API confirms that the flight is still available at the quoted price.
    ALWAYS call this before creating a booking to avoid price discrepancies.

    Args:
        flight_offer: Flight offer object from amadeus_search_flights result
                      (single offer from data array)

    Returns:
        Dictionary containing:
        - data: Priced flight offer with confirmed price
        - warnings: Any warnings (e.g., price changes)
        - errors: Error information if pricing failed

    Common Errors:
        - 37200 PRICE DISCREPANCY: Price has changed since search
        - 38196 SEGMENT SELL FAILURE: Flight no longer available

    Example:
        >>> offer = search_result["data"][0]  # Select first offer
        >>> priced = await amadeus_price_flight(offer)
        >>> if not priced.get("errors"):
        ...     # Price confirmed, proceed to booking
    """
    try:
        token = await get_amadeus_token()

        logger.info(f"Confirming price for flight offer: {flight_offer.get('id', 'unknown')}")

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{AMADEUS_BASE_URL}/v1/shopping/flight-offers/pricing",
                json={
                    "data": {
                        "type": "flight-offers-pricing",
                        "flightOffers": [flight_offer],
                    }
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data = response.json()

            # Check for warnings (price changes)
            warnings = data.get("warnings", [])
            if warnings:
                logger.warning(f"Price confirmation warnings: {warnings}")

            logger.info("Price confirmed successfully")
            return data

    except httpx.HTTPStatusError as e:
        logger.error(f"Price confirmation failed: {e.response.status_code} - {e.response.text}")
        try:
            error_data = e.response.json()
            return error_data  # Return Amadeus error structure
        except Exception:
            return {
                "errors": [
                    {
                        "status": e.response.status_code,
                        "title": "PRICE CONFIRMATION FAILED",
                        "detail": e.response.text,
                    }
                ]
            }
    except Exception as e:
        logger.error(f"Price confirmation error: {e}")
        return {"errors": [{"title": "UNEXPECTED ERROR", "detail": str(e)}]}


# @mcp.tool()  # Commented out - using direct function calls for now
async def amadeus_create_booking(
    flight_offer: dict,
    travelers: list[dict],
) -> dict:
    """
    Create flight booking and generate PNR (Passenger Name Record).

    IMPORTANT FOR SELF-SERVICE USERS:
    - Do NOT include payment information (handled by consolidator)
    - Ensure flight_offer is from amadeus_price_flight (confirmed price)
    - All traveler information must be complete and accurate

    Args:
        flight_offer: Priced flight offer from amadeus_price_flight
        travelers: List of traveler objects with required information

    Traveler Object Structure:
        {
            "id": "1",  # Unique ID starting from "1"
            "dateOfBirth": "1990-01-01",
            "name": {
                "firstName": "JOHN",
                "lastName": "DOE"
            },
            "gender": "MALE",  # MALE or FEMALE
            "contact": {
                "emailAddress": "john.doe@example.com",
                "phones": [{
                    "deviceType": "MOBILE",
                    "countryCallingCode": "30",
                    "number": "6912345678"
                }]
            },
            "documents": [{  # Required for international flights
                "documentType": "PASSPORT",
                "birthPlace": "Athens",
                "issuanceLocation": "Athens",
                "issuanceDate": "2020-01-01",
                "number": "AB123456",
                "expiryDate": "2030-01-01",
                "issuanceCountry": "GR",
                "validityCountry": "GR",
                "nationality": "GR",
                "holder": true
            }]
        }

    Returns:
        Dictionary containing:
        - data: Flight order with PNR and booking details
        - errors: Error information if booking failed

    Common Errors:
        - INVALID FORMAT: Including payment for self-service account
        - PRICE DISCREPANCY: Price changed (call amadeus_price_flight again)
        - Missing traveler information

    Example:
        >>> travelers = [{
        ...     "id": "1",
        ...     "dateOfBirth": "1990-05-15",
        ...     "name": {"firstName": "JOHN", "lastName": "DOE"},
        ...     "gender": "MALE",
        ...     "contact": {
        ...         "emailAddress": "john@example.com",
        ...         "phones": [{"deviceType": "MOBILE", "countryCallingCode": "1", "number": "1234567890"}]
        ...     }
        ... }]
        >>> booking = await amadeus_create_booking(priced_offer["data"]["flightOffers"][0], travelers)
        >>> pnr = booking["data"]["associatedRecords"][0]["reference"]
    """
    try:
        token = await get_amadeus_token()

        logger.info(f"Creating booking for {len(travelers)} traveler(s)")

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{AMADEUS_BASE_URL}/v1/booking/flight-orders",
                json={
                    "data": {
                        "type": "flight-order",
                        "flightOffers": [flight_offer],
                        "travelers": travelers,
                        # NOTE: No payment for self-service accounts
                    }
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data = response.json()

            # Extract PNR
            pnr = "N/A"
            if "data" in data and "associatedRecords" in data["data"]:
                records = data["data"]["associatedRecords"]
                if records:
                    pnr = records[0].get("reference", "N/A")

            logger.info(f"Booking created successfully - PNR: {pnr}")
            return data

    except httpx.HTTPStatusError as e:
        logger.error(f"Booking creation failed: {e.response.status_code} - {e.response.text}")
        try:
            error_data = e.response.json()
            return error_data  # Return Amadeus error structure
        except Exception:
            return {
                "errors": [
                    {
                        "status": e.response.status_code,
                        "title": "BOOKING CREATION FAILED",
                        "detail": e.response.text,
                    }
                ]
            }
    except Exception as e:
        logger.error(f"Booking creation error: {e}")
        return {"errors": [{"title": "UNEXPECTED ERROR", "detail": str(e)}]}


# @mcp.tool()  # Commented out - using direct function calls for now
async def amadeus_search_location(
    keyword: str,
    subtype: str = "CITY,AIRPORT",
    limit: int = 5
) -> dict:
    """
    Search for airports and cities by name to get IATA codes.

    This tool converts city/airport names to IATA codes for use with flight search.
    Use this when users provide city names instead of IATA codes.

    Args:
        keyword: City or airport name to search for (e.g., "Athens", "New York", "Paris")
        subtype: Type of locations to search - "CITY", "AIRPORT", or "CITY,AIRPORT" (default: "CITY,AIRPORT")
        limit: Maximum number of results to return (default: 5, max: 20)

    Returns:
        Dictionary containing:
        - data: List of matching locations with IATA codes, names, and addresses
        - meta: Metadata about the search results

    Response Structure:
        {
            "data": [
                {
                    "type": "location",
                    "subType": "CITY",
                    "name": "Athens",
                    "detailedName": "Athens, Greece",
                    "iataCode": "ATH",
                    "address": {
                        "cityName": "Athens",
                        "countryCode": "GR"
                    }
                }
            ],
            "meta": {"count": 1}
        }

    Example Usage:
        >>> # Convert city name to IATA code
        >>> result = await amadeus_search_location("Athens")
        >>> iata_code = result["data"][0]["iataCode"]  # "ATH"

        >>> # Search for airports only
        >>> result = await amadeus_search_location("New York", subtype="AIRPORT")
        >>> # Returns JFK, LGA, EWR airports

        >>> # Search for cities only
        >>> result = await amadeus_search_location("Paris", subtype="CITY")
        >>> # Returns PAR (city code covering all Paris airports)

    Common Use Cases:
        - User says "Athens" → Get "ATH"
        - User says "New York" → Get "NYC" (city) or "JFK", "LGA", "EWR" (airports)
        - User says "London" → Get "LON" (city) or "LHR", "LGW", "STN" (airports)
        - Typo handling: "Atens" → Still finds "Athens" (fuzzy matching)

    Tips:
        - Use subtype="CITY" to get a single code covering all airports in a city
        - Use subtype="AIRPORT" when user specifies a specific airport
        - First result is usually the most relevant (main city/airport)
    """
    try:
        token = await get_amadeus_token()

        params = {
            "subType": subtype,
            "keyword": keyword,
            "page[limit]": min(limit, 20),  # Amadeus max is 20
        }

        logger.info(f"Searching locations for keyword: '{keyword}' (subtype: {subtype})")

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{AMADEUS_BASE_URL}/v1/reference-data/locations",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            data = response.json()

            num_results = len(data.get("data", []))
            if num_results > 0:
                top_match = data["data"][0]
                logger.info(
                    f"Found {num_results} location(s) - Top match: "
                    f"{top_match.get('name')} ({top_match.get('iataCode')})"
                )
            else:
                logger.warning(f"No locations found for keyword: '{keyword}'")

            return data

    except httpx.HTTPStatusError as e:
        logger.error(f"Location search failed: {e.response.status_code} - {e.response.text}")
        return {
            "error": True,
            "status_code": e.response.status_code,
            "message": e.response.text,
            "data": [],
            "meta": {"count": 0},
        }
    except Exception as e:
        logger.error(f"Location search error: {e}")
        return {
            "error": True,
            "message": str(e),
            "data": [],
            "meta": {"count": 0},
        }


# Health check endpoint
# @mcp.tool()  # Commented out - using direct function calls for now
async def amadeus_health_check() -> dict:
    """
    Check Amadeus API connectivity and credentials.

    Returns:
        Dictionary with health status
    """
    try:
        token = await get_amadeus_token()
        return {
            "status": "healthy",
            "api_url": AMADEUS_BASE_URL,
            "credentials_configured": bool(AMADEUS_API_KEY and AMADEUS_API_SECRET),
            "token_cached": bool(_token_cache.get("token")),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


