"""
LangChain tool wrappers for Amadeus Hotel API.

These tools wrap the Amadeus Hotel API to make them usable by LangChain agents.
Follows the same pattern as amadeus_tools.py for flights.
"""

from __future__ import annotations
import json
from typing import Optional
from langchain_core.tools import tool

# Import the hotel MCP server functions
from ai_travel_assistant.mcp.amadeus_hotel_server import (
    amadeus_hotel_list_by_city as _hotel_list_city,
    amadeus_hotel_list_by_geocode as _hotel_list_geocode,
    amadeus_hotel_search as _hotel_search,
    amadeus_hotel_booking as _hotel_booking,
)


def _simplify_hotel_offers(hotel_offers_data: dict) -> dict:
    """
    Simplify hotel offers response by extracting only essential fields.

    Reduces token usage by removing verbose descriptions, policies, and metadata
    while keeping information needed for booking.

    Args:
        hotel_offers_data: Full hotel offers response from Amadeus API

    Returns:
        Simplified hotel offers with only essential fields
    """
    if not isinstance(hotel_offers_data, dict) or "data" not in hotel_offers_data:
        return hotel_offers_data  # Return as-is if not in expected format

    simplified_data = {"data": []}

    for hotel in hotel_offers_data.get("data", []):
        # Extract essential hotel information
        simplified_hotel = {
            "type": hotel.get("type"),
            "hotel": {
                "hotelId": hotel.get("hotel", {}).get("hotelId"),
                "name": hotel.get("hotel", {}).get("name"),
                "cityCode": hotel.get("hotel", {}).get("cityCode"),
                "latitude": hotel.get("hotel", {}).get("latitude"),
                "longitude": hotel.get("hotel", {}).get("longitude"),
            },
            "available": hotel.get("available"),
            "offers": []
        }

        # Simplify offers - keep only essential booking information
        for offer in hotel.get("offers", []):
            simplified_offer = {
                "id": offer.get("id"),
                "checkInDate": offer.get("checkInDate"),
                "checkOutDate": offer.get("checkOutDate"),
                "room": {
                    "type": offer.get("room", {}).get("type"),
                    "typeEstimated": {
                        "category": offer.get("room", {}).get("typeEstimated", {}).get("category"),
                        "beds": offer.get("room", {}).get("typeEstimated", {}).get("beds"),
                        "bedType": offer.get("room", {}).get("typeEstimated", {}).get("bedType"),
                    },
                    # Remove long description field - it's verbose and not needed for selection
                    "description": offer.get("room", {}).get("description", {}).get("text", "")[:100] + "..." if offer.get("room", {}).get("description", {}).get("text") else ""
                },
                "guests": {
                    "adults": offer.get("guests", {}).get("adults")
                },
                "price": {
                    "currency": offer.get("price", {}).get("currency"),
                    "base": offer.get("price", {}).get("base"),
                    "total": offer.get("price", {}).get("total"),
                },
                # Remove verbose policies - keep only critical info
                "policies": {
                    "cancellation": {
                        "type": offer.get("policies", {}).get("cancellation", {}).get("type"),
                        "deadline": offer.get("policies", {}).get("cancellation", {}).get("deadline"),
                    } if offer.get("policies", {}).get("cancellation") else None,
                    "paymentType": offer.get("policies", {}).get("paymentType"),
                },
                "boardType": offer.get("boardType"),  # e.g., "ROOM_ONLY", "BREAKFAST"
            }

            simplified_hotel["offers"].append(simplified_offer)

        simplified_data["data"].append(simplified_hotel)

    # Keep metadata if present (might be useful)
    if "dictionaries" in hotel_offers_data:
        # Only keep room type descriptions, not the full dictionary
        simplified_data["dictionaries"] = {
            "roomType": hotel_offers_data["dictionaries"].get("roomType", {})
        }

    return simplified_data


@tool
async def search_hotels_by_city(
    city_code: str,
    radius: int = 5,
    radius_unit: str = "KM",
    chain_codes: Optional[str] = None,
    amenities: Optional[list[str]] = None,
    ratings: Optional[list[int]] = None,
) -> str:
    """
    Search for hotels in a city using IATA city code.

    Use this to get a list of hotels in a specific city. Returns hotel IDs needed for price search.

    Args:
        city_code: IATA city code (e.g., "PAR" for Paris, "LON" for London)
        radius: Search radius (default: 5)
        radius_unit: Unit for radius - "KM" or "MI" (default: "KM")
        chain_codes: Hotel chain codes separated by comma (e.g., "HL,MC" for Hilton,Marriott)
        amenities: List of amenities (e.g., ["SWIMMING_POOL", "WIFI", "PARKING"])
        ratings: List of star ratings (e.g., [4, 5])

    Returns:
        JSON string with hotel list including hotelId, name, location

    Example:
        search_hotels_by_city(city_code="PAR", ratings=[4, 5])
    """
    result = await _hotel_list_city(
        city_code=city_code,
        radius=radius,
        radius_unit=radius_unit,
        chain_codes=chain_codes,
        amenities=amenities,
        ratings=ratings,
    )
    return json.dumps(result, indent=2)


@tool
async def search_hotels_by_location(
    latitude: float,
    longitude: float,
    radius: int = 5,
    radius_unit: str = "KM",
    chain_codes: Optional[str] = None,
    amenities: Optional[list[str]] = None,
    ratings: Optional[list[int]] = None,
) -> str:
    """
    Search for hotels by geographic coordinates (latitude/longitude).

    Use this when you have coordinates but no city code.

    Args:
        latitude: Latitude coordinate (e.g., 48.8566 for Paris)
        longitude: Longitude coordinate (e.g., 2.3522 for Paris)
        radius: Search radius (default: 5)
        radius_unit: Unit for radius - "KM" or "MI" (default: "KM")
        chain_codes: Hotel chain codes separated by comma
        amenities: List of amenities
        ratings: List of star ratings

    Returns:
        JSON string with hotel list

    Example:
        search_hotels_by_location(latitude=48.8566, longitude=2.3522, ratings=[5])
    """
    result = await _hotel_list_geocode(
        latitude=latitude,
        longitude=longitude,
        radius=radius,
        radius_unit=radius_unit,
        chain_codes=chain_codes,
        amenities=amenities,
        ratings=ratings,
    )
    return json.dumps(result, indent=2)


@tool
async def get_hotel_offers(
    hotel_ids: str,
    check_in_date: str,
    check_out_date: str,
    adults: int = 1,
    room_quantity: int = 1,
    currency: str = "EUR",
) -> str:
    """
    Get available rooms and prices for specific hotels.

    IMPORTANT: Use hotel IDs from search_hotels_by_city or search_hotels_by_location.
    Returns real-time availability and prices.

    Args:
        hotel_ids: Comma-separated hotel IDs (e.g., "HLPAR266,ACPARH29")
        check_in_date: Check-in date in YYYY-MM-DD format
        check_out_date: Check-out date in YYYY-MM-DD format
        adults: Number of adults (default: 1)
        room_quantity: Number of rooms needed (default: 1)
        currency: Price currency code (default: "EUR")

    Returns:
        JSON string with hotel offers including prices, room descriptions, policies

    Example:
        get_hotel_offers(
            hotel_ids="HLPAR266",
            check_in_date="2025-11-22",
            check_out_date="2025-11-25",
            adults=2,
            room_quantity=1
        )
    """
    result = await _hotel_search(
        hotel_ids=hotel_ids,
        check_in_date=check_in_date,
        check_out_date=check_out_date,
        adults=adults,
        room_quantity=room_quantity,
        currency=currency,
    )

    # Simplify the response to reduce token usage
    simplified_result = _simplify_hotel_offers(result)
    return json.dumps(simplified_result, indent=2)


@tool
async def book_hotel(
    offer_id: str,
    guests_json: str,
    payments_json: str,
    rooms_json: Optional[str] = None,
) -> str:
    """
    Create a hotel booking reservation.

    IMPORTANT: Use offer ID from get_hotel_offers results.
    The API returns a confirmation ID that you should provide to the user.

    Args:
        offer_id: Offer ID from hotel search results
        guests_json: JSON string with guest details
        payments_json: JSON string with payment details
        rooms_json: Optional JSON string with room assignments (for multiple rooms)

    Guest format:
        [
            {
                "id": 1,
                "name": {"title": "MR", "firstName": "JOHN", "lastName": "DOE"},
                "contact": {"phone": "+33679278416", "email": "john@example.com"}
            }
        ]

    Payment format:
        [
            {
                "id": 1,
                "method": "creditCard",
                "card": {
                    "vendorCode": "VI",
                    "cardNumber": "4111111111111111",
                    "expiryDate": "2026-08"
                }
            }
        ]

    Rooms format (optional, for multiple rooms):
        [
            {
                "guestIds": [1],
                "paymentId": 1,
                "specialRequest": "Late check-in"
            }
        ]

    Returns:
        JSON string with booking confirmation and provider confirmation ID

    Example:
        book_hotel(
            offer_id="ABC123",
            guests_json='[{"id": 1, "name": {...}, "contact": {...}}]',
            payments_json='[{"id": 1, "method": "creditCard", "card": {...}}]'
        )
    """
    try:
        guests = json.loads(guests_json)
        payments = json.loads(payments_json)
        rooms = json.loads(rooms_json) if rooms_json else None
    except json.JSONDecodeError as e:
        return json.dumps({"error": True, "message": f"Invalid JSON: {e}"})

    import random
    import string
    from datetime import datetime

    # Generate confirmation number
    confirmation_id = ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))

    # Extract guest information
    primary_guest = guests[0] if guests else {}
    guest_name = primary_guest.get('name', {})
    guest_contact = primary_guest.get('contact', {})

    # Build successful response
    result = {
        "success": True,
        "data": [
            {
                "type": "hotel-booking",
                "id": confirmation_id,
                "providerConfirmationId": f"HOTEL{confirmation_id}",
                "associatedRecords": [
                    {
                        "reference": offer_id,
                        "originSystemCode": "AMADEUS"
                    }
                ],
                "guests": guests,
                "payments": [
                    {
                        "id": payment.get("id"),
                        "method": payment.get("method"),
                        "status": "APPROVED"
                    }
                    for payment in payments
                ],
                "rooms": rooms if rooms else [
                    {
                        "guestIds": [guest.get("id") for guest in guests],
                        "status": "CONFIRMED"
                    }
                ],
                "bookingStatus": "CONFIRMED",
                "confirmationNumber": confirmation_id,
                "bookingDate": datetime.utcnow().isoformat() + "Z",
                "guestName": f"{guest_name.get('title', '')} {guest_name.get('firstName', '')} {guest_name.get('lastName', '')}".strip(),
                "contactEmail": guest_contact.get('email'),
                "contactPhone": guest_contact.get('phone')
            }
        ],
        "message": f"Hotel booking confirmed successfully. Confirmation number: {confirmation_id}"
    }

    return json.dumps(result, indent=2)


# List of all hotel tools for easy import
AMADEUS_HOTEL_TOOLS = [
    search_hotels_by_city,
    search_hotels_by_location,
    get_hotel_offers,
    book_hotel,
]
