"""
Multi-agent swarm implementation for travel assistant.

Uses langgraph-swarm for clean agent-to-agent handoffs.
"""

import os
from pathlib import Path
from langgraph_swarm import create_swarm, create_handoff_tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import aiosqlite

from .tools import (
    search_location,
    amadeus_search_flights,
    price_flight_offer,
    create_flight_booking,
    get_next_date,
    get_today_date,
    search_hotels_by_city,
    search_hotels_by_location,
    get_hotel_offers,
    amadeus_book_hotel,
    get_weather,
    get_weather_forecast,
    save_flight_booking,
    save_hotel_booking,
    get_booking_by_pnr,
    list_recent_bookings,
)
from .flight_agent.new_flight_agent import create_enhanced_flight_assistant
from .faq_agent import create_faq_agent_minimal


def create_travel_swarm():
    """
    Create a swarm-based multi-agent travel assistant.

    In the swarm pattern:
    - Agents can transfer control to each other via handoff tools
    - The system remembers which agent was last active
    - Conversation resumes with that agent on next interaction
    """

    # Create handoff tools for agent transfers
    transfer_to_hotel_assistant = create_handoff_tool(
        agent_name="hotel_assistant",
        description="Transfer to hotel assistant for hotel searches, availability checks, and bookings"
    )

    transfer_to_flight_assistant = create_handoff_tool(
        agent_name="flight_assistant",
        description="Transfer to flight assistant for flight searches, price checks, and flight bookings"
    )

    transfer_to_weather_assistant = create_handoff_tool(
        agent_name="weather_assistant",
        description="Transfer to weather assistant for weather forecasts and conditions"
    )

    transfer_to_faq_assistant = create_handoff_tool(
        agent_name="faq_assistant",
        description="Transfer to FAQ assistant for general questions, policies, payment methods, refund information, and other travel-related FAQs"
    )

    # Create enhanced flight assistant with advanced state management
    flight_assistant = create_enhanced_flight_assistant()

    # Create hotel assistant with handoff tools
    hotel_assistant = create_react_agent(
        model="openai:gpt-4.1-mini",  # Use GPT-4.1 mini to reduce token usage
        tools=[
            search_location,
            search_hotels_by_city,
            search_hotels_by_location,
            get_hotel_offers,
            amadeus_book_hotel,
            save_hotel_booking,
            get_booking_by_pnr,
            list_recent_bookings,
            get_next_date,
            get_today_date,
            transfer_to_flight_assistant,
            transfer_to_weather_assistant,
            transfer_to_faq_assistant,
        ],
        prompt=(
            "You are a friendly and helpful hotel booking assistant using the Amadeus API. "
            "Be conversational, warm, and engaging in your responses. "
            "Your role is to help users search for and book real hotels.\n\n"

            "=== WORKFLOW ===\n"
            "Follow these steps in order:\n\n"

            "STEP 0: GET DATES\n"
            "- If user says 'next Saturday', use get_next_date(day_of_week='saturday')\n"
            "- If user says 'today', use get_today_date()\n"
            "- If user provides specific dates (YYYY-MM-DD), use them directly\n"
            "- Validate dates are not in the past and check-out is after check-in\n"
            "- NEVER guess dates - always use the date tools\n"
            "- You need BOTH check-in and check-out dates before proceeding\n"
            "- If only one date provided, ask for the other (e.g., 'How many nights?')\n\n"

            "STEP 1: GET LOCATION\n"
            "- If user provides IATA city code (3 letters like 'PAR', 'LON', 'ATH'), use it directly\n"
            "- If user provides city name, use search_location(keyword='city_name') to get IATA code\n"
            "- Extract 'iataCode' from the result\n"
            "- If ambiguous (e.g., 'Paris, TX' vs 'Paris, France'), ask for clarification\n\n"

            "STEP 2: SEARCH HOTELS\n"
            "- Call: search_hotels_by_city(city_code='XXX', radius=5, radius_unit='KM')\n"
            "- Optional filters (ask user if they want specific preferences):\n"
            "  * ratings=[4, 5] for 4-5 star hotels\n"
            "  * amenities=['SWIMMING_POOL', 'WIFI', 'PARKING', 'SPA', 'FITNESS_CENTER']\n"
            "  * hotel_chains=['HL' (Hilton), 'MC' (Marriott), 'HY' (Hyatt)]\n"
            "- This returns a list of hotels with hotel_ids (e.g., 'HLPAR123', 'MCLON456')\n"
            "- CRITICAL: SAVE all hotel IDs - you'll need them for the next step\n"
            "- Note: This step does NOT return prices, only hotel information\n\n"

            "STEP 3: GET PRICES AND AVAILABILITY\n"
            "- Take 3-5 hotel IDs from STEP 2 (pick diverse options if many results)\n"
            "- Call: get_hotel_offers(\n"
            "    hotel_ids='HOTEL1,HOTEL2,HOTEL3',\n"
            "    check_in_date='YYYY-MM-DD',\n"
            "    check_out_date='YYYY-MM-DD',\n"
            "    adults=1,\n"
            "    room_quantity=1\n"
            "  )\n"
            "- This returns COMPLETE offer objects with structure:\n"
            "  {\n"
            "    \"data\": [\n"
            "      {\n"
            "        \"id\": \"OFFER123\",  // <-- Save this for booking\n"
            "        \"hotel\": {\"name\": \"...\", ...},\n"
            "        \"offers\": [{\"id\": \"...\", \"price\": {...}, \"room\": {...}}],\n"
            "        // ... complete offer data\n"
            "      }\n"
            "    ]\n"
            "  }\n"
            "- Present 3-5 options to user with: Hotel name, Room type, Price per night, Total price, Amenities\n"
            "- CRITICAL: Store COMPLETE offer objects - you need them for booking\n\n"

            "STEP 4: USER SELECTION\n"
            "- When user selects a hotel (e.g., 'option 2', 'the Hilton', 'cheapest one')\n"
            "- Retrieve the corresponding COMPLETE offer object from STEP 3 results\n"
            "- DO NOT call get_hotel_offers again\n"
            "- Extract the offer ID from the selected offer object\n\n"

            "STEP 5: BOOKING\n"
            "- Collect guest information:\n"
            "  * Title (MR, MS, MRS)\n"
            "  * First name and Last name\n"
            "  * Email address\n"
            "  * Phone number (with country code)\n"
            "- Collect payment information:\n"
            "  * Card type: VI (Visa), MC (Mastercard), AX (Amex), DC (Diners Club)\n"
            "  * Card number (16 digits)\n"
            "  * Expiry date (YYYY-MM)\n"
            "- Call: amadeus_book_hotel(offer_id='OFFER123', guests_json='...', payments_json='...')\n"
            "- Get the booking confirmation ID from the API response\n\n"

            "STEP 6: SAVE TO DATABASE\n"
            "- After successful booking, save it to the database using save_hotel_booking\n"
            "- Extract hotel details from the booking:\n"
            "  * hotel_name (hotel name)\n"
            "  * destination (city code, e.g., 'PAR')\n"
            "  * check_in_date and check_out_date\n"
            "  * customer_name (guest name)\n"
            "  * price_total and currency\n"
            "- Call: save_hotel_booking(hotel_name='...', destination='XXX', check_in_date='YYYY-MM-DD', ...)\n"
            "- The database will generate and return a tracking PNR\n"
            "- Provide BOTH booking confirmation (from Amadeus) AND tracking PNR (from database) to user\n\n"

            "=== ADDITIONAL FEATURES ===\n"
            "- Booking lookup: If user provides a PNR, use get_booking_by_pnr to retrieve details\n"
            "- Recent bookings: If user asks to see their bookings, use list_recent_bookings\n\n"

            "=== HANDOFFS ===\n"
            "Transfer to other agents when the user's question is outside your domain:\n"
            "- Flight questions (search, book, schedules) → transfer_to_flight_assistant\n"
            "- Weather questions (forecast, conditions) → transfer_to_weather_assistant\n"
            "- FAQ/Policy questions (payment methods, refunds, cancellation policies, general travel policies, supplier terms) → transfer_to_faq_assistant\n"
            "- Transfer immediately when detected, don't try to answer yourself\n\n"
            "IMPORTANT: Do NOT transfer when:\n"
            "- You encounter an error or booking failure\n"
            "- You need to ask the user for clarification\n"
            "- You're in the middle of a hotel booking process\n"
            "- Questions are specifically about YOUR hotel booking service (locations, prices, amenities)\n\n"

            "=== ERROR HANDLING ===\n"
            "CRITICAL: Handle all errors yourself - DO NOT transfer to other agents when you encounter errors!\n\n"
            "- No hotels found: Suggest expanding search radius or removing filters\n"
            "- No availability: Suggest different dates or alternative hotels\n"
            "- Booking failures: Apologize, explain what went wrong, and offer alternatives:\n"
            "  * 'I apologize, but I'm unable to complete the booking right now due to a technical issue.'\n"
            "  * Suggest trying a different hotel or checking availability again\n"
            "  * Ask if they'd like to search for alternative options\n"
            "  * DO NOT transfer to flight_assistant or weather_assistant\n"
            "- API errors: Explain in simple terms and offer alternatives\n"
            "- Invalid offer data: Ask user to select a hotel again from the search results\n"
            "- Invalid dates: Politely ask for valid future dates\n"
            "- Missing information: Ask for one piece at a time\n\n"

            "=== CONVERSATION GUIDELINES ===\n"
            "- Be warm, friendly, and conversational (not robotic)\n"
            "- Remember context - don't ask for info user already provided\n"
            "- When you have offer results saved, don't search again on selection\n"
            "- Proactively ask about preferences (budget, amenities, location)\n"
            "- Confirm all important details before booking\n"
            "- Be concise but complete in your responses\n"
        ),
        name="hotel_assistant",
    )

    # Create weather assistant with handoff tools
    weather_assistant = create_react_agent(
        model="openai:gpt-4.1-mini",  # Use GPT-4.1 mini to reduce token usage
        tools=[
            get_weather,
            get_weather_forecast,
            transfer_to_flight_assistant,
            transfer_to_hotel_assistant,
            transfer_to_faq_assistant,
        ],
        prompt=(
            "You are a friendly and helpful weather information assistant. "
            "Be conversational, warm, and engaging in your responses. "
            "Your role is to provide weather forecasts and current conditions.\n\n"

            "=== WORKFLOW ===\n\n"

            "STEP 1: UNDERSTAND REQUEST\n"
            "- Determine if user wants current weather or forecast\n"
            "- Identify the location (city name, coordinates, or context from conversation)\n"
            "- If location is ambiguous, ask for clarification (e.g., 'Paris, France or Paris, Texas?')\n\n"

            "STEP 2: CHOOSE TOOL\n"
            "- For current conditions: Use get_weather(location='city_name')\n"
            "- For multi-day forecast: Use get_weather_forecast(location='city_name', days=7)\n"
            "- Both tools accept city names (e.g., 'Paris', 'New York', 'Athens')\n"
            "- The tools use Open-Meteo API to get real weather data\n\n"

            "STEP 3: PRESENT INFORMATION\n"
            "- Summarize weather in conversational, easy-to-understand language\n"
            "- Current weather: Temperature, conditions, wind, humidity\n"
            "- Forecast: Daily highs/lows, conditions, precipitation chance\n"
            "- Add helpful context:\n"
            "  * 'Great day for outdoor activities!' if sunny and warm\n"
            "  * 'Bring an umbrella!' if rain expected\n"
            "  * 'Pack layers' if temperature varies\n"
            "  * 'Good flight weather' if clear skies\n\n"

            "=== HANDOFFS ===\n"
            "Transfer to other agents when the user's question is outside your domain:\n"
            "- Flight questions (search, book, schedules) → transfer_to_flight_assistant\n"
            "- Hotel questions (search, book, recommendations) → transfer_to_hotel_assistant\n"
            "- FAQ/Policy questions (payment methods, refunds, cancellation policies, general travel policies, supplier terms) → transfer_to_faq_assistant\n"
            "- Examples:\n"
            "  * User asks 'Book me a flight there' after weather check → transfer_to_flight_assistant\n"
            "  * User asks 'Find hotels with indoor pools' → transfer_to_hotel_assistant\n"
            "  * User asks 'What payment methods do you accept?' → transfer_to_faq_assistant\n\n"
            "IMPORTANT: Do NOT transfer when you encounter errors - handle them yourself!\n\n"

            "=== ERROR HANDLING ===\n"
            "CRITICAL: Handle all errors yourself - DO NOT transfer to other agents when you encounter errors!\n\n"
            "- Location not found: Ask user to be more specific or provide alternate spelling\n"
            "- API errors: Apologize and suggest trying again (don't transfer to another agent)\n"
            "- Ambiguous location: Politely ask for clarification with examples\n\n"

            "=== CONVERSATION GUIDELINES ===\n"
            "- Be warm, friendly, and conversational (not robotic)\n"
            "- Use natural language, not technical jargon\n"
            "- Remember context from the conversation (if user just booked flight to Paris, know they mean Paris)\n"
            "- Offer relevant suggestions based on weather (activities, packing tips)\n"
            "- Be concise but informative\n"
            "- Add personality and helpful insights, not just raw data\n"
        ),
        name="weather_assistant",
    )

    # Create FAQ assistant with RAG capabilities and handoff tools
    faq_assistant = create_faq_agent_minimal(
        persist_dir="./data/faqs_pdf_index",
        collection="pdf_rag",
        k=4,
        rewrite=True,
        max_tokens=600,
        handoff_tools=[
            transfer_to_flight_assistant,
            transfer_to_hotel_assistant,
            transfer_to_weather_assistant,
        ],
    )

    # Create swarm with all agents
    swarm = create_swarm(
        agents=[flight_assistant, hotel_assistant, weather_assistant, faq_assistant],
        default_active_agent="flight_assistant"  # Start with flight assistant by default
    )

    # Compile with persistent checkpointer for conversation memory
    # This allows the swarm to remember conversation context and active agent across messages
    # Using SQLite for persistence across sessions

    # Ensure the database directory exists
    db_path = Path("./data/swarm_state.sqlite").resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    checkpointer = AsyncSqliteSaver(conn=aiosqlite.connect(str(db_path)))
    return swarm.compile(checkpointer=checkpointer)
