"""Tools for individual agents in the multi-agent system."""

from datetime import datetime, timedelta
from dotenv import load_dotenv

# Load environment variables BEFORE importing Amadeus tools
load_dotenv()

from langchain_core.tools import tool
from ai_travel_assistant.tools.weather import weather_tool
from ai_travel_assistant.tools.amadeus_tools import (
    search_location,
    search_flights as amadeus_search_flights,
    price_flight_offer,
    create_flight_booking,
)
from ai_travel_assistant.tools.amadeus_hotel_tools import (
    search_hotels_by_city,
    search_hotels_by_location,
    get_hotel_offers,
    book_hotel as amadeus_book_hotel,
)


# Date helper tool
@tool
def get_next_date(day_of_week: str) -> str:
    """Get the date for the next occurrence of a specific day of the week.

    Args:
        day_of_week: Day name (e.g., "Monday", "Tuesday", "Saturday")

    Returns:
        Date in YYYY-MM-DD format

    Example:
        get_next_date("Saturday") -> "2025-10-18"
    """
    days = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6,
    }

    day_of_week_lower = day_of_week.lower()
    if day_of_week_lower not in days:
        return f"Invalid day: {day_of_week}. Use Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday."

    today = datetime.now()
    target_day = days[day_of_week_lower]
    current_day = today.weekday()

    # Calculate days until next occurrence
    days_ahead = target_day - current_day
    if days_ahead <= 0:  # Target day already happened this week
        days_ahead += 7

    next_date = today + timedelta(days=days_ahead)
    return next_date.strftime("%Y-%m-%d")


@tool
def get_today_date() -> str:
    """Get today's date in YYYY-MM-DD format.

    Returns:
        Today's date in YYYY-MM-DD format
    """
    return datetime.now().strftime("%Y-%m-%d")


# Hotel Assistant Tools
@tool
def book_hotel(hotel_name: str, check_in: str, check_out: str, guests: int = 1) -> str:
    """Book a hotel room for specific dates.

    Args:
        hotel_name: Name of the hotel
        check_in: Check-in date in YYYY-MM-DD format
        check_out: Check-out date in YYYY-MM-DD format
        guests: Number of guests (default: 1)

    Returns:
        Confirmation message with booking details
    """
    return f"Successfully booked a stay at {hotel_name} from {check_in} to {check_out} for {guests} guest(s)."


@tool
def search_hotels(location: str, check_in: str, check_out: str) -> str:
    """Search for available hotels in a location for specific dates.

    Args:
        location: City or area to search for hotels
        check_in: Check-in date in YYYY-MM-DD format
        check_out: Check-out date in YYYY-MM-DD format

    Returns:
        List of available hotels
    """
    return f"Found 8 hotels in {location} available from {check_in} to {check_out}: Grand Plaza Hotel, Riverside Inn, Downtown Suites, Harbor View Hotel, City Center Lodge, Parkside Hotel, Ocean Breeze Resort, Mountain View Inn."


# Weather Assistant Tools
@tool
def get_weather(location: str, country_code: str | None = None) -> str:
    """Get current weather and forecast for a city using real weather data.

    Args:
        location: City or location name (e.g., "Paris", "New York")
        country_code: Optional ISO 3166 country code (e.g., "FR", "US")

    Returns:
        JSON string with current weather and forecast information
    """
    return weather_tool(city=location, country_code=country_code)


@tool
def get_weather_forecast(location: str, country_code: str | None = None) -> str:
    """Get weather forecast for a location using real weather data.

    Args:
        location: City or location name (e.g., "Paris", "New York")
        country_code: Optional ISO 3166 country code (e.g., "FR", "US")

    Returns:
        JSON string with current weather and 3-day forecast
    """
    return weather_tool(city=location, country_code=country_code)


# Database Tools - Import bookings database utilities
from ai_travel_assistant.utils.bookings_db import get_bookings_db
import json


@tool
def save_flight_booking(
    origin: str,
    destination: str,
    departure_date: str,
    customer_name: str,
    flight_number: str = None,
    return_date: str = None,
    price_total: str = None,
    currency: str = "EUR",
    booking_data_json: str = None
) -> str:
    """Save a flight booking to the database.

    Use this tool AFTER successfully creating a flight booking to persist it for tracking.

    Args:
        origin: Origin airport code (e.g., "ATH")
        destination: Destination airport code (e.g., "JFK")
        departure_date: Departure date in YYYY-MM-DD format
        customer_name: Passenger full name
        flight_number: Flight number (optional, e.g., "A3123")
        return_date: Return date for round-trip (optional, YYYY-MM-DD)
        price_total: Total price (optional, e.g., "250.00")
        currency: Currency code (default: "EUR")
        booking_data_json: Full booking data as JSON string (optional)

    Returns:
        JSON string with booking confirmation including PNR (Passenger Name Record)

    Example:
        save_flight_booking(
            origin="ATH",
            destination="JFK",
            departure_date="2025-10-15",
            customer_name="John Doe",
            flight_number="A3123",
            price_total="450.00",
            currency="EUR"
        )
    """
    try:
        db = get_bookings_db()
        booking = db.create_booking(
            origin=origin,
            destination=destination,
            start_date=departure_date,
            end_date=return_date,
            flight_number=flight_number,
            customer_name=customer_name,
            price_total=price_total,
            currency=currency,
            booking_data=booking_data_json
        )
        return json.dumps({
            "success": True,
            "pnr": booking["pnr"],
            "booking_id": booking["id"],
            "message": f"Flight booking saved successfully. PNR: {booking['pnr']}"
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
            "message": "Failed to save flight booking to database"
        })


@tool
def save_hotel_booking(
    hotel_name: str,
    destination: str,
    check_in_date: str,
    check_out_date: str,
    customer_name: str,
    price_total: str = None,
    currency: str = "EUR",
    booking_data_json: str = None
) -> str:
    """Save a hotel booking to the database.

    Use this tool AFTER successfully creating a hotel booking to persist it for tracking.

    Args:
        hotel_name: Name of the hotel
        destination: City/location code (e.g., "PAR" for Paris)
        check_in_date: Check-in date in YYYY-MM-DD format
        check_out_date: Check-out date in YYYY-MM-DD format
        customer_name: Guest full name
        price_total: Total price (optional, e.g., "350.00")
        currency: Currency code (default: "EUR")
        booking_data_json: Full booking data as JSON string (optional)

    Returns:
        JSON string with booking confirmation including PNR (confirmation number)

    Example:
        save_hotel_booking(
            hotel_name="Grand Plaza Hotel",
            destination="PAR",
            check_in_date="2025-10-15",
            check_out_date="2025-10-17",
            customer_name="Jane Smith",
            price_total="350.00",
            currency="EUR"
        )
    """
    try:
        db = get_bookings_db()
        booking = db.create_booking(
            origin=destination,  # For hotels, origin = destination
            destination=destination,
            start_date=check_in_date,
            end_date=check_out_date,
            hotel_name=hotel_name,
            customer_name=customer_name,
            price_total=price_total,
            currency=currency,
            booking_data=booking_data_json
        )
        return json.dumps({
            "success": True,
            "pnr": booking["pnr"],
            "booking_id": booking["id"],
            "message": f"Hotel booking saved successfully. Confirmation: {booking['pnr']}"
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
            "message": "Failed to save hotel booking to database"
        })


@tool
def get_booking_by_pnr(pnr: str) -> str:
    """Retrieve a booking by its PNR (Passenger Name Record / Confirmation Number).

    Use this tool to look up existing bookings when customers provide their confirmation code.

    Args:
        pnr: Passenger Name Record / Confirmation number (e.g., "AB12CD")

    Returns:
        JSON string with booking details or error if not found

    Example:
        get_booking_by_pnr(pnr="AB12CD")
    """
    try:
        db = get_bookings_db()
        booking = db.get_booking(pnr)
        if booking:
            return json.dumps({
                "success": True,
                "booking": booking
            })
        else:
            return json.dumps({
                "success": False,
                "message": f"No booking found with PNR: {pnr}"
            })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
            "message": "Failed to retrieve booking from database"
        })


@tool
def list_recent_bookings(limit: int = 10) -> str:
    """List recent bookings from the database.

    Use this tool to show customers their recent bookings or for general tracking.

    Args:
        limit: Maximum number of bookings to return (default: 10, max: 100)

    Returns:
        JSON string with list of recent bookings

    Example:
        list_recent_bookings(limit=5)
    """
    try:
        db = get_bookings_db()
        # Cap limit at 100
        limit = min(limit, 100)
        bookings = db.list_bookings(limit=limit)
        return json.dumps({
            "success": True,
            "count": len(bookings),
            "bookings": bookings
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
            "message": "Failed to retrieve bookings from database"
        })
