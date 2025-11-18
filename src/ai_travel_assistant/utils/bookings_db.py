"""
Database module for storing flight bookings.

Uses SQLite to persist booking information for tracking and audit purposes.
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import random
import string

from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)


class BookingsDatabase:
    """Manages flight booking storage in SQLite."""

    def __init__(self, db_path: str = "./data/bookings.sqlite"):
        """
        Initialize bookings database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing BookingsDatabase at: {db_path}")
        self._init_db()

    def _init_db(self):
        """Create bookings table if it doesn't exist."""
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS bookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pnr TEXT UNIQUE NOT NULL,
                    customer_name TEXT,
                    origin TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT,
                    flight_number TEXT,
                    hotel_name TEXT,
                    price_total TEXT,
                    currency TEXT,
                    booking_data TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.commit()
            logger.info("Bookings table initialized")

    def generate_pnr(self) -> str:
        """
        Generate a random 6-character PNR (Passenger Name Record).

        Returns:
            PNR string (e.g., "AB12CD")
        """
        # Format: 2 letters + 4 alphanumeric
        letters = ''.join(random.choices(string.ascii_uppercase, k=2))
        numbers = ''.join(random.choices(string.digits, k=2))
        suffix = ''.join(random.choices(string.ascii_uppercase, k=2))
        return f"{letters}{numbers}{suffix}"

    def create_booking(
        self,
        origin: str,
        destination: str,
        start_date: str,
        end_date: Optional[str] = None,
        flight_number: Optional[str] = None,
        customer_name: Optional[str] = None,
        hotel_name: Optional[str] = None,
        price_total: Optional[str] = None,
        currency: Optional[str] = None,
        booking_data: Optional[str] = None,
        pnr: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create a new booking record.

        Args:
            origin: Origin airport/city code
            destination: Destination airport/city code
            start_date: Departure date (YYYY-MM-DD)
            end_date: Return date (optional)
            flight_number: Flight number (optional)
            customer_name: Customer name (optional)
            hotel_name: Hotel name (optional)
            price_total: Total price (optional)
            currency: Currency code (optional)
            booking_data: JSON string of full booking data (optional)
            pnr: PNR (auto-generated if not provided)

        Returns:
            Dict with booking details including generated PNR
        """
        if not pnr:
            pnr = self.generate_pnr()

        now = datetime.utcnow().isoformat()

        with sqlite3.connect(str(self.db_path)) as conn:
            cursor = conn.execute("""
                INSERT INTO bookings (
                    pnr, customer_name, origin, destination,
                    start_date, end_date, flight_number, hotel_name,
                    price_total, currency, booking_data,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pnr, customer_name, origin, destination,
                start_date, end_date, flight_number, hotel_name,
                price_total, currency, booking_data,
                now, now
            ))
            conn.commit()
            booking_id = cursor.lastrowid

        logger.info(f"Created booking: PNR={pnr}, ID={booking_id}")

        return {
            "id": booking_id,
            "pnr": pnr,
            "customer_name": customer_name,
            "origin": origin,
            "destination": destination,
            "start_date": start_date,
            "end_date": end_date,
            "flight_number": flight_number,
            "hotel_name": hotel_name,
            "price_total": price_total,
            "currency": currency,
            "created_at": now
        }

    def get_booking(self, pnr: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a booking by PNR.

        Args:
            pnr: Passenger Name Record

        Returns:
            Booking dict or None if not found
        """
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM bookings WHERE pnr = ?
            """, (pnr,))
            row = cursor.fetchone()

        if row:
            return dict(row)
        return None

    def list_bookings(self, limit: int = 100) -> list[Dict[str, Any]]:
        """
        List recent bookings.

        Args:
            limit: Maximum number of bookings to return

        Returns:
            List of booking dicts
        """
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM bookings
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()

        return [dict(row) for row in rows]


# Singleton instance
_db_instance: Optional[BookingsDatabase] = None


def get_bookings_db() -> BookingsDatabase:
    """Get singleton BookingsDatabase instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = BookingsDatabase()
    return _db_instance