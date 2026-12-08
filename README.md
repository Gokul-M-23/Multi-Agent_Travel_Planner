# Multi-Agent Travel Planner (Python + NVIDIA NIM)

A framework-free multi-agent travel planning application built in Python using the `Agent` + `agent_as_tool()` pattern, powered by **NVIDIA NIM** (`nvidia/nemotron-3.5-super-vl-120b-a12b`), **FastAPI**, and **Server-Sent Events (SSE)** for a live side-by-side agent dashboard.

## Architecture

```mermaid
flowchart TD
    UI["Web UI (SSE Live Stream)"] --> Sup["Supervisor Agent (MAX_STEPS=12)"]
    Sup -->|"Parallel (asyncio.gather)"| Flt["Flight Agent (search_flights)"]
    Sup -->|"Parallel (asyncio.gather)"| Htl["Hotel Agent (search_hotels)"]
    Sup -->|"Deterministic Python"| Cost["calculate_trip_cost()"]
    Flt --> Sup
    Htl --> Sup
    Cost -->|"Over budget? Retry up to 2x"| Sup
    Sup -->|"Final Trip Plan"| UI
```

### Agents & Guardrails

- **Supervisor Agent (`app.py`)**: Splits the user request, delegates to specialist agents in the same step so they run in parallel, verifies total cost via `calculate_trip_cost` (never LLM math), retries up to **2 times** for cheaper options if over budget, and produces the final plan (or closest option if nothing fits).
- **Flight Agent (`app.py`, `tools.py`)**: Restricted to `search_flights` only. Finds the cheapest flights matching dates and time preference.
- **Hotel Agent (`app.py`, `tools.py`)**: Restricted to `search_hotels` only. Finds hotels matching location, dates, and guest capacity.
- **Guardrails (`agent.py`)**:
  - `MAX_STEPS` cap on every agent (`12`) to prevent infinite loops.
  - Isolated toolsets per specialist.
  - Deterministic Python arithmetic in `calculate_trip_cost`.
  - Per-session chat memory (`SESSIONS` in `app.py`) for follow-up replies, with a **New Chat** reset button.

## Project Structure

```text
travel_planner/
├── .env                # NVIDIA_API_KEY and optional NVIDIA_MODEL
├── requirements.txt    # Python dependencies
├── agent.py            # Agent class, MAX_STEPS guardrail, parallel tool calls, agent_as_tool()
├── tools.py            # Mock flight/hotel inventory & deterministic cost calculation
├── app.py              # FastAPI server, SSE streaming, session memory, agent wiring
├── static/
│   └── index.html      # Live UI (Supervisor + side-by-side Flight & Hotel feeds)
└── README.md
```

## How to Run

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Create `.env` in the `travel_planner/` root**

   ```env
   NVIDIA_API_KEY=nvapi-your-key-here
   NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
   ```

3. **Start the FastAPI server**

   ```bash
   python -m uvicorn app:app --reload
   ```

4. **Open the Web UI**
   Visit `http://127.0.0.1:8000` in your browser and click **Plan Trip**.

## Sample Queries

1. **Fits within budget (parallel delegation, no retries needed)**

   > `Plan a 3-night trip from Chennai to Goa (2026-12-20 to 2026-12-23) for 2 guests. Morning flights preferred. Total budget is 35000 INR.`

2. **Over budget (triggers retries & closest-option explanation)**

   > `Plan a 3-night trip from Chennai to Goa (2026-12-20 to 2026-12-23) for 2 guests. Morning flights preferred. Total budget is 12000 INR.`

3. **Flight-only request (only Flight Agent runs)**

   > `Book a flight from Chennai to Goa on 2027-01-15.`

4. **Multi-turn chat memory test**
   - First message: `Find a hotel in Goa under 20000`
   - Follow-up message: `2026-12-20 to 2026-12-23, 2 guests, total`
