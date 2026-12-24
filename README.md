# COURTSIDE AI

Streamlit NBA dashboard with a 30-day fixture calendar, persistent SQLite schedule cache, live scoreboard, configurable bookmaker totals feed, and saved betslip history.

## Run / deploy
- Main file: `courtside_ai_fixed.py`
- Backend: `courtside_backend.py`
- Dependencies: `requirements.txt`
- Streamlit Community Cloud: deploy the repository and select `courtside_ai_fixed.py`.

## Schedule cache
The app fetches the NBA CDN season schedule and stores the next 30 days in `courtside_ai.db`. It refreshes automatically at most every 6 hours, or when the user presses **Refresh NBA schedule now**. Cached fixtures remain available if the source is temporarily unavailable. The calendar displays tip-off in South African Standard Time (Africa/Johannesburg).

## Persistence warning
SQLite works for testing, but Streamlit Community Cloud's local filesystem may reset or be ephemeral across restarts/redeployments. For durable multi-device betting history and schedule cache, connect a persistent hosted database (for example PostgreSQL) before relying on it long-term.

## Odds provider
Set `ODDS_API_URL` and `ODDS_API_KEY` in Streamlit Secrets only when using a provider whose response matches the adapter's expected events/bookmakers/markets/outcomes schema and supports Betway totals. This is not a direct Betway API integration.

## Model status
The validated historical Ridge prediction engine is not included in this online build. The market calculator is illustrative and the app must not be treated as issuing validated betting picks yet.
