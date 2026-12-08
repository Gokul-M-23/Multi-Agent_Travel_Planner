from typing import Any, Dict, Optional

# --- Mock Flight Inventory ---
FLIGHTS_DB = [
    {"id": "FL-101", "airline": "IndiGo", "origin": "Chennai", "destination": "Goa", "date": "2026-12-20", "departure": "06:30", "period": "morning", "price": 5200},
    {"id": "FL-102", "airline": "Air India", "origin": "Chennai", "destination": "Goa", "date": "2026-12-20", "departure": "09:15", "period": "morning", "price": 6800},
    {"id": "FL-103", "airline": "Akasa Air", "origin": "Chennai", "destination": "Goa", "date": "2026-12-20", "departure": "14:20", "period": "afternoon", "price": 4600},
    {"id": "FL-104", "airline": "SpiceJet", "origin": "Chennai", "destination": "Goa", "date": "2026-12-20", "departure": "20:10", "period": "evening", "price": 4100},
    {"id": "FL-201", "airline": "IndiGo", "origin": "Goa", "destination": "Chennai", "date": "2026-12-23", "departure": "08:00", "period": "morning", "price": 5400},
    {"id": "FL-202", "airline": "Akasa Air", "origin": "Goa", "destination": "Chennai", "date": "2026-12-23", "departure": "16:45", "period": "afternoon", "price": 4300},
    {"id": "FL-203", "airline": "SpiceJet", "origin": "Goa", "destination": "Chennai", "date": "2026-12-23", "departure": "21:30", "period": "evening", "price": 3900},
    {"id": "FL-301", "airline": "IndiGo", "origin": "Chennai", "destination": "Goa", "date": "2027-01-15", "departure": "07:45", "period": "morning", "price": 4900},
    {"id": "FL-302", "airline": "Akasa Air", "origin": "Chennai", "destination": "Goa", "date": "2027-01-15", "departure": "15:10", "period": "afternoon", "price": 4200},
]

# --- Mock Hotel Inventory ---
HOTELS_DB = [
    {"id": "HT-301", "name": "Taj Resort & Convention", "location": "Goa", "max_guests": 4, "price_per_night": 11500, "rating": 4.8},
    {"id": "HT-302", "name": "Lemon Tree Amarante", "location": "Goa", "max_guests": 3, "price_per_night": 7200, "rating": 4.4},
    {"id": "HT-303", "name": "Zostel Goa Candolim", "location": "Goa", "max_guests": 2, "price_per_night": 3400, "rating": 4.2},
    {"id": "HT-304", "name": "Palm Grove Boutique Inn", "location": "Goa", "max_guests": 2, "price_per_night": 4800, "rating": 4.3},
]


# --- Flight Agent Tool ---
SEARCH_FLIGHTS_SCHEMA = { 
    "name": "search_flights",
    "description": "Search available flights by origin, destination, date, and optional time preference or max price.",
    "input_schema": {
        "type": "object",
        "properties": {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "time_preference": {
                "type": "string",
                "enum": ["morning", "afternoon", "evening", "any"],
                "default": "any",
            },
            "max_price": {"type": "number", "description": "Optional max price per ticket"},
        },
        "required": ["origin", "destination", "date"],
    },
}


async def search_flights(
    origin: str,
    destination: str,
    date: str,
    time_preference: str = "any",
    max_price: Optional[float] = None,
) -> Dict[str, Any]:
    matches = [
        f
        for f in FLIGHTS_DB
        if f["origin"].lower() == origin.lower()
        and f["destination"].lower() == destination.lower()
        and f["date"] == date
    ]

    if time_preference and time_preference.lower() != "any":
        pref_matches = [f for f in matches if f["period"] == time_preference.lower()]
        if pref_matches:
            matches = pref_matches

    if max_price is not None:
        matches = [f for f in matches if f["price"] <= max_price]

    matches.sort(key=lambda x: x["price"])
    return {"flights": matches, "count": len(matches)}


# --- Hotel Agent Tool ---
SEARCH_HOTELS_SCHEMA = {
    "name": "search_hotels",
    "description": "Search hotels matching location, guest count, and optional max price per night.",
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "check_in": {"type": "string", "description": "YYYY-MM-DD"},
            "check_out": {"type": "string", "description": "YYYY-MM-DD"},
            "guests": {"type": "integer"},
            "max_price_per_night": {"type": "number"},
        },
        "required": ["location", "check_in", "check_out", "guests"],
    },
}


async def search_hotels(
    location: str,
    check_in: str,
    check_out: str,
    guests: int,
    max_price_per_night: Optional[float] = None,
) -> Dict[str, Any]:
    matches = [
        h
        for h in HOTELS_DB
        if h["location"].lower() == location.lower() and h["max_guests"] >= guests
    ]
    if max_price_per_night is not None:
        matches = [h for h in matches if h["price_per_night"] <= max_price_per_night]

    matches.sort(key=lambda x: x["price_per_night"])
    return {
        "check_in": check_in,
        "check_out": check_out,
        "guests": guests,
        "hotels": matches,
        "count": len(matches),
    }


# --- Supervisor Deterministic Cost Tool ---
CALCULATE_COST_SCHEMA = {
    "name": "calculate_trip_cost",
    "description": "Deterministically calculate total flight + hotel cost and compare against customer budget.",
    "input_schema": {
        "type": "object",
        "properties": {
            "flight_total": {"type": "number", "description": "Total flight cost for all travelers (round-trip)"},
            "hotel_price_per_night": {"type": "number"},
            "nights": {"type": "integer"},
            "budget": {"type": "number"},
        },
        "required": ["flight_total", "hotel_price_per_night", "nights", "budget"],
    },
}


async def calculate_trip_cost(
    flight_total: float,
    hotel_price_per_night: float,
    nights: int,
    budget: float,
) -> Dict[str, Any]:
    hotel_total = round(hotel_price_per_night * nights, 2)
    grand_total = round(flight_total + hotel_total, 2)
    difference = round(budget - grand_total, 2)
    within_budget = grand_total <= budget

    return {
        "flight_total": round(flight_total, 2),
        "hotel_price_per_night": round(hotel_price_per_night, 2),
        "nights": nights,
        "hotel_total": hotel_total,
        "grand_total": grand_total,
        "budget": round(budget, 2),
        "within_budget": within_budget,
        "difference": difference,  # positive = under budget, negative = over budget
    }