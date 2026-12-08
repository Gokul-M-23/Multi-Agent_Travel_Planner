import asyncio
import json
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from agent import Agent, agent_as_tool
from tools import (
    CALCULATE_COST_SCHEMA,
    SEARCH_FLIGHTS_SCHEMA,
    SEARCH_HOTELS_SCHEMA,
    calculate_trip_cost,
    search_flights,
    search_hotels,
)

load_dotenv()

app = FastAPI(title="Multi-Agent Travel Planner (NVIDIA NIM)")
app.mount("/static", StaticFiles(directory="static"), name="static")

MAX_STEPS = 8


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/api/plan")
async def stream_plan(prompt: str = Query(...)):
    queue: asyncio.Queue = asyncio.Queue()

    async def on_event(event: dict):
        await queue.put(event)

    # 1. Specialist: Flight Agent (only flight tools)
    flight_agent = Agent(
        name="Flight Agent",
        system_prompt=(
            "You are the Flight Specialist. Use `search_flights` to find the cheapest "
            "flights matching the requested route, dates, and time preference. "
            "If a max_price is given and no preferred-time flight fits, check `time_preference='any'` "
            "and return the cheapest available option. Always include exact flight IDs and prices."
        ),
        tools=[SEARCH_FLIGHTS_SCHEMA],
        tool_handlers={"search_flights": search_flights},
        max_steps=MAX_STEPS,
        on_event=on_event,
    )

    # 2. Specialist: Hotel Agent (only hotel tools)
    hotel_agent = Agent(
        name="Hotel Agent",
        system_prompt=(
            "You are the Hotel Specialist. Use `search_hotels` to find hotels matching "
            "the location, dates, guest count, and any max_price_per_night constraint. "
            "Return the cheapest matching option with exact hotel name, rating, and price per night."
        ),
        tools=[SEARCH_HOTELS_SCHEMA],
        tool_handlers={"search_hotels": search_hotels},
        max_steps=MAX_STEPS,
        on_event=on_event,
    )

    # Wrap specialists as tools for the Supervisor
    flight_schema, flight_handler = agent_as_tool(
        flight_agent,
        "delegate_flight_agent",
        "Delegate flight search tasks to the Flight Agent.",
    )
    hotel_schema, hotel_handler = agent_as_tool(
        hotel_agent,
        "delegate_hotel_agent",
        "Delegate hotel search tasks to the Hotel Agent.",
    )

    # 3. Supervisor Agent
    supervisor = Agent(
        name="Supervisor Agent",
        system_prompt=(
            "You are the Travel Planner Supervisor.\n"
            "Follow these rules strictly:\n"
            "1. If the user asks for both flights and hotels, delegate to `delegate_flight_agent` and "
            "`delegate_hotel_agent` IN THE SAME STEP so they run in parallel. If the user only asks for "
            "a flight (or only a hotel), call ONLY that specialist agent.\n"
            "2. Never do cost arithmetic yourself. Always call `calculate_trip_cost` with the "
            "total flight cost (multiply per-person round-trip by guest count if needed), "
            "hotel price per night, number of nights, and customer budget.\n"
            "3. If `within_budget` is false, ask the relevant specialist(s) for a cheaper option "
            "(specifying a target max price). You may retry AT MOST 2 times.\n"
            "4. Re-run `calculate_trip_cost` after each retry.\n"
            "5. If nothing fits the budget after 2 retries, state clearly that no option fits "
            "the budget and present the closest (cheapest) option.\n"
            "6. Your final reply MUST include: Flight details, Hotel details, Cost breakdown, "
            "and Total compared against the Budget."
        ),
        tools=[flight_schema, hotel_schema, CALCULATE_COST_SCHEMA],
        tool_handlers={
            "delegate_flight_agent": flight_handler,
            "delegate_hotel_agent": hotel_handler,
            "calculate_trip_cost": calculate_trip_cost,
        },
        max_steps=MAX_STEPS,
        on_event=on_event,
    )

    async def runner():
        try:
            final_plan = await supervisor.run(prompt)
            await queue.put({"agent": "system", "type": "complete", "text": final_plan})
        except Exception as exc:
            await queue.put({"agent": "system", "type": "error", "text": str(exc)})
        finally:
            await queue.put(None)

    asyncio.create_task(runner())

    async def event_stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")