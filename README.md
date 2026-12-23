# COURTSIDE AI — Online test build

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run courtside_ai_fixed.py
   ```

## Deploy online with Streamlit Community Cloud
1. Create a GitHub repository and upload all four files:
   - `courtside_ai_fixed.py`
   - `courtside_backend.py`
   - `requirements.txt`
   - `README.md`
2. In Streamlit Community Cloud, choose **Deploy an app**, select the repository,
   branch, and `courtside_ai_fixed.py`.
3. Deploy. The dashboard uses South African time (`Africa/Johannesburg`).

## Refresh behavior
- UI clock and page refresh: every 1 second.
- NBA scoreboard HTTP request: cached for 15 seconds.
- Odds provider HTTP request: cached for 30 seconds.
This is deliberate: refreshing a browser every second must not send an API
request every second or risk provider rate limits.

## Betway odds connection
The app does not scrape Betway or bypass login/region controls. It expects a
third-party odds provider that is licensed/authorized to distribute Betway
markets and provides an API compatible with the adapter in the app.

Set these in Streamlit **App settings → Secrets**:
```toml
ODDS_API_URL = "https://your-provider.example/nba/odds"
ODDS_API_KEY = "your-provider-key"
```
The provider must accept query parameters `apiKey`, `bookmakers=betway`,
`markets=totals` and return an Odds-API-style JSON payload with
`events[].bookmakers[].markets[].outcomes[]`, including outcome `name`,
`price`, and `point`. Provider formats vary; the adapter may need adjustment
to match your chosen provider. Without credentials the odds panel reports
that it is not configured; it will not invent prices or lines.

## Model status
The prediction engine intentionally remains disabled until the validated Ridge
model and its historical feature pipeline are integrated and tested. The
calculator in the Market Decision tab is explicitly illustrative and does not
claim to be a Courtside prediction.

## Persistence note
SQLite is suitable for a simple test deployment, but some free cloud hosts use
ephemeral filesystems. For durable betslip storage after redeploys, connect a
managed persistent database (for example PostgreSQL) before production use.
