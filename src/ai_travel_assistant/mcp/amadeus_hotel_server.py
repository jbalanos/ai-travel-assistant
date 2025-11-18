"""
Amadeus Hotel Booking MCP Server.

Provides tools for the complete hotel booking flow:
1. amadeus_hotel_list_by_city - Search hotels by city code
2. amadeus_hotel_list_by_geocode - Search hotels by coordinates
3. amadeus_hotel_search - Get available rooms and prices
4. amadeus_hotel_booking - Create hotel booking
"""

import os
import httpx
from typing import Optional, Any
from datetime import datetime, timedelta
from fastmcp import FastMCP

from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)

# Initialize FastMCP server
mcp = FastMCP("amadeus-hotel-booking")

# Amadeus API configuration (shared with flight server)
AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY", "")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET", "")
AMADEUS_BASE_URL = os.getenv("AMADEUS_BASE_URL", "https://test.api.amadeus.com")

# Token cache (simple in-memory cache, shared with flight server)
_token_cache: dict[str, Any] = {}


async def get_amadeus_token() -> str:
    """
    Get Amadeus API access token.
    Implements caching to avoid unnecessary token requests.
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

        # Cache token
        token = data["access_token"]
        expires_in = data.get("expires_in", 1799)
        _token_cache["token"] = token
        _token_cache["expires_at"] = now + timedelta(seconds=expires_in - 300)

        logger.info("Amadeus token obtained successfully")
        return token


async def amadeus_hotel_list_by_city(
    city_code: str,
    radius: int = 5,
    radius_unit: str = "KM",
    chain_codes: Optional[str] = None,
    amenities: Optional[list[str]] = None,
    ratings: Optional[list[int]] = None,
) -> dict:
    """
    Search for hotels in a city using IATA city code.

    Returns list of hotels with hotelId needed for price search.
    """
    token = await get_amadeus_token()

    params = {
        "cityCode": city_code,
        "radius": radius,
        "radiusUnit": radius_unit,
    }

    if chain_codes:
        params["chainCodes"] = chain_codes
    if amenities:
        params["amenities"] = ",".join(amenities)
    if ratings:
        params["ratings"] = ",".join(map(str, ratings))

    logger.info(f"Searching hotels in city: {city_code}")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{AMADEUS_BASE_URL}/v1/reference-data/locations/hotels/by-city",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Found {len(data.get('data', []))} hotels in {city_code}")
                return data
            else:
                error_msg = response.text
                logger.error(f"Hotel list failed: {response.status_code} - {error_msg}")
                return {
                    "error": True,
                    "status": response.status_code,
                    "message": error_msg,
                }
    except httpx.HTTPError as e:
        logger.error(f"HTTP error in hotel list: {e}")
        return {"error": True, "message": str(e)}


async def amadeus_hotel_list_by_geocode(
    latitude: float,
    longitude: float,
    radius: int = 5,
    radius_unit: str = "KM",
    chain_codes: Optional[str] = None,
    amenities: Optional[list[str]] = None,
    ratings: Optional[list[int]] = None,
) -> dict:
    """
    Search for hotels by geographic coordinates.
    """
    token = await get_amadeus_token()

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "radius": radius,
        "radiusUnit": radius_unit,
    }

    if chain_codes:
        params["chainCodes"] = chain_codes
    if amenities:
        params["amenities"] = ",".join(amenities)
    if ratings:
        params["ratings"] = ",".join(map(str, ratings))

    logger.info(f"Searching hotels at ({latitude}, {longitude})")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{AMADEUS_BASE_URL}/v1/reference-data/locations/hotels/by-geocode",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Found {len(data.get('data', []))} hotels at location")
                return data
            else:
                error_msg = response.text
                logger.error(f"Hotel list failed: {response.status_code} - {error_msg}")
                return {
                    "error": True,
                    "status": response.status_code,
                    "message": error_msg,
                }
    except httpx.HTTPError as e:
        logger.error(f"HTTP error in hotel list: {e}")
        return {"error": True, "message": str(e)}


async def amadeus_hotel_search(
    hotel_ids: str,
    check_in_date: str,
    check_out_date: str,
    adults: int = 1,
    room_quantity: int = 1,
    currency: str = "EUR",
) -> dict:
    """
    Get available rooms and prices for specific hotels.

    Returns real-time availability and prices (no additional validation needed).
    """
    token = await get_amadeus_token()

    params = {
        "hotelIds": hotel_ids,
        "checkInDate": check_in_date,
        "checkOutDate": check_out_date,
        "adults": adults,
        "roomQuantity": room_quantity,
        "currency": currency,
    }

    logger.info(f"Searching hotel offers for: {hotel_ids} ({check_in_date} to {check_out_date})")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{AMADEUS_BASE_URL}/v3/shopping/hotel-offers",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )

            if response.status_code == 200:
                data = response.json()
                offers_count = sum(len(hotel.get("offers", [])) for hotel in data.get("data", []))
                logger.info(f"Found {offers_count} hotel offers")
                return data
            else:
                error_msg = response.text
                logger.error(f"Hotel search failed: {response.status_code} - {error_msg}")
                return {
                    "error": True,
                    "status": response.status_code,
                    "message": error_msg,
                }
    except httpx.HTTPError as e:
        logger.error(f"HTTP error in hotel search: {e}")
        return {"error": True, "message": str(e)}


async def amadeus_hotel_booking(
    offer_id: str,
    guests: list[dict],
    payments: list[dict],
    rooms: Optional[list[dict]] = None,
) -> dict:
    """
    Create hotel booking reservation.

    Returns booking confirmation with provider confirmation ID.
    """
    token = await get_amadeus_token()

    # Build booking payload
    booking_data = {
        "data": {
            "offerId": offer_id,
            "guests": guests,
            "payments": payments,
        }
    }

    if rooms:
        booking_data["data"]["rooms"] = rooms

    logger.info(f"Creating hotel booking for offer: {offer_id}")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{AMADEUS_BASE_URL}/v1/booking/hotel-bookings",
                json=booking_data,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )

            if response.status_code in [200, 201]:
                data = response.json()
                booking_ids = [b.get("id") for b in data.get("data", [])]
                logger.info(f"Hotel booking successful: {booking_ids}")
                return data
            else:
                error_msg = response.text
                logger.error(f"Hotel booking failed: {response.status_code} - {error_msg}")
                return {
                    "error": True,
                    "status": response.status_code,
                    "message": error_msg,
                }
    except httpx.HTTPError as e:
        logger.error(f"HTTP error in hotel booking: {e}")
        return {"error": True, "message": str(e)}
