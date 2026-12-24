"""COURTSIDE AI — NBA data powered by SportAPI.ai."""
from __future__ import annotations
import os, sqlite3, uuid
from datetime import datetime, timezone, timedelta, date
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from courtside_backend import initialize_database, market_assessment, utc_now

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("COURTSIDE_DB_PATH", str(APP_DIR / "courtside_ai.db")))
SAST = ZoneInfo("Africa/Johannesburg")
API_BASE = "https://sportapi.ai/api"
REQUEST_TIMEOUT = 20
SCHEDULE_REFRESH_HOURS = 6

st.set_page_config(page_title="COURTSIDE AI", page_icon="🏀", layout="wide")
initialize_database(DB_PATH)
st_autorefresh(interval=1000, key="courtside_refresh")


def secret_value(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "")).strip()


def api_headers() -> dict:
    key = secret_value("SPORTAPI_KEY")
    if not key:
        raise ValueError("SPORTAPI_KEY is missing from Streamlit Secrets.")
    return {"X-Api-Key": key, "Accept": "application/json"}


def api_get(endpoint: str, params: dict | None = None) -> dict:
    response = requests.get(f"{API_BASE}{endpoint}", headers=api_headers(), params=params or {}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("SportAPI returned an unexpected response.")
    if payload.get("success") is False:
        raise ValueError(payload.get("error", "SportAPI request failed."))
    return payload


def now_sast_dt() -> datetime:
    return datetime.now(SAST)


def now_sast() -> str:
    return now_sast_dt().strftime("%A, %d %B %Y • %H:%M:%S SAST")


def connect_db():
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _schedule_stale() -> bool:
    with connect_db() as db:
        row = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        count = db.execute("SELECT COUNT(*) FROM schedule_games").fetchone()[0]
    if not row or count == 0:
        return True
    try:
        last = datetime.fromisoformat(row[0])
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - last >= timedelta(hours=SCHEDULE_REFRESH_HOURS)
    except ValueError:
        return True


def sync_schedule(force: bool = False):
    today = now_sast_dt().date()
    end = today + timedelta(days=30)
    if not force and not _schedule_stale():
        with connect_db() as db:
            count = db.execute("SELECT COUNT(*) FROM schedule_games WHERE game_date_sast BETWEEN ? AND ?", (today.isoformat(), end.isoformat())).fetchone()[0]
            stamp = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        return count, "Using saved SportAPI schedule.", stamp[0] if stamp else ""
    try:
        payload = api_get("/basketball/leagues/nba/games", {"status": "scheduled", "limit": 200})
        records = payload.get("data", [])
        if not isinstance(records, list):
            raise ValueError("Unexpected schedule data format.")
        parsed = []
        for game in records:
            home, away = game.get("home") or {}, game.get("away") or {}
            start = game.get("start")
            if not start:
                continue
            tip = datetime.fromisoformat(start.replace("Z", "+00:00"))
            if tip.tzinfo is None:
                tip = tip.replace(tzinfo=timezone.utc)
            local_date = tip.astimezone(SAST).date()
            if not today <= local_date <= end:
                continue
            game_id = str(game.get("id") or "")
            if not game_id:
                continue
            parsed.append({
                "event_id": game_id, "game_date_sast": local_date.isoformat(),
                "tipoff_utc": tip.astimezone(timezone.utc).isoformat(),
                "away_team": away.get("name", "Unknown"), "home_team": home.get("name", "Unknown"),
                "away_code": away.get("abbreviation"), "home_code": home.get("abbreviation"),
                "status": game.get("status", "Scheduled"), "raw_status": None,
                "away_score": away.get("score"), "home_score": home.get("score"),
                "season": str(game.get("season") or "")
            })
        if not parsed:
            raise ValueError("SportAPI returned no upcoming NBA fixtures within the next 30 days. Existing saved data was preserved.")
        stamp = utc_now()
        with connect_db() as db:
            db.executemany("""INSERT INTO schedule_games (event_id,game_date_sast,tipoff_utc,away_team,home_team,away_code,home_code,status,raw_status,away_score,home_score,season,source_updated_utc)
            VALUES (:event_id,:game_date_sast,:tipoff_utc,:away_team,:home_team,:away_code,:home_code,:status,:raw_status,:away_score,:home_score,:season,:source_updated_utc)
            ON CONFLICT(event_id) DO UPDATE SET game_date_sast=excluded.game_date_sast,tipoff_utc=excluded.tipoff_utc,away_team=excluded.away_team,home_team=excluded.home_team,away_code=excluded.away_code,home_code=excluded.home_code,status=excluded.status,raw_status=excluded.raw_status,away_score=excluded.away_score,home_score=excluded.home_score,season=excluded.season,source_updated_utc=excluded.source_updated_utc""", [{**g, "source_updated_utc": stamp} for g in parsed])
            db.execute("""INSERT INTO data_sync(data_key,last_success_utc,source,record_count) VALUES('nba_schedule',?,'SportAPI.ai',?)
            ON CONFLICT(data_key) DO UPDATE SET last_success_utc=excluded.last_success_utc,source=excluded.source,record_count=excluded.record_count""", (stamp, len(parsed)))
            db.execute("DELETE FROM schedule_games WHERE game_date_sast < ?", (today.isoformat(),))
        return len(parsed), f"Successfully updated from SportAPI.ai: {len(parsed)} upcoming games.", stamp
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        with connect_db() as db:
            count = db.execute("SELECT COUNT(*) FROM schedule_games WHERE game_date_sast BETWEEN ? AND ?", (today.isoformat(), end.isoformat())).fetchone()[0]
            stamp = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        return count, f"SportAPI schedule error: {error}. Showing previously saved fixtures.", stamp[0] if stamp else ""


def load_schedule(start: date, end: date) -> pd.DataFrame:
    with connect_db() as db:
        return pd.read_sql_query("SELECT * FROM schedule_games WHERE game_date_sast BETWEEN ? AND ? ORDER BY game_date_sast,tipoff_utc", db, params=(start.isoformat(), end.isoformat()))


@st.cache_data(ttl=60, show_spinner=False)
def fetch_scoreboard():
    try:
        payload = api_get("/basketball/games/live", {"league": "nba"})
        records = payload.get("data", [])
        games = []
        for game in records:
            home, away = game.get("home") or {}, game.get("away") or {}
            games.append({"Game ID": game.get("id"), "Away Team": away.get("name"), "Away Score": away.get("score"), "Home Team": home.get("name"), "Home Score": home.get("score"), "Period": game.get("status"), "Clock": game.get("clock") or "—", "Season": game.get("season")})
        return games, "Connected to SportAPI.ai", utc_now()
    except (requests.RequestException, ValueError, TypeError) as error:
        return [], f"Live data unavailable: {error}", utc_now()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_betway_totals():
    url, key = secret_value("ODDS_API_URL"), secret_value("ODDS_API_KEY")
    if not url or not key:
        return [], "Odds API not configured.", ""
    try:
        response = requests.get(url, params={"apiKey": key, "bookmakers": "betway", "markets": "totals"}, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
        events = payload if isinstance(payload, list) else payload.get("events", [])
        rows = []
        for event in events:
            for bookmaker in event.get("bookmakers", []):
                if str(bookmaker.get("key", "")).lower() != "betway":
                    continue
                for market in bookmaker.get("markets", []):
                    if market.get("key") != "totals":
                        continue
                    for outcome in market.get("outcomes", []):
                        try:
                            price, line = float(outcome["price"]), float(outcome["point"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        if outcome.get("name") not in ["Over", "Under"]:
                            continue
                        rows.append({"event_id": str(event.get("id", "")), "away": event.get("away_team", ""), "home": event.get("home_team", ""), "selection": outcome["name"], "line": line, "decimal_odds": price, "bookmaker": "Betway"})
        return rows, f"{len(rows)} odds selections retrieved.", utc_now()
    except (requests.RequestException, ValueError, TypeError) as error:
        return [], f"Odds provider error: {error}", utc_now()


def save_slip(label, bookmaker, stake, legs, notes=""):
    slip_id, created = str(uuid.uuid4()), utc_now()
    with connect_db() as db:
        db.execute("INSERT INTO bet_slips (slip_id,label,bookmaker,created_at_utc,stake,notes) VALUES (?,?,?,?,?,?)", (slip_id, label, bookmaker, created, stake, notes))
        for leg in legs:
            db.execute("INSERT INTO bet_legs (slip_id,event_id,away_team,home_team,market,selection,line,decimal_odds,model_probability,created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?)", (slip_id, leg.get("event_id"), leg["away"], leg["home"], leg.get("market", "Full-game total"), leg["selection"], leg.get("line"), leg["decimal_odds"], leg.get("model_probability"), created))
    return slip_id


def load_slips():
    with connect_db() as db:
        return pd.read_sql_query("""SELECT s.slip_id,s.label,s.bookmaker,s.created_at_utc,s.stake,s.status,COUNT(l.leg_id) AS legs,
        GROUP_CONCAT(l.away_team || ' @ ' || l.home_team || ': ' || l.selection || ' ' || COALESCE(CAST(l.line AS TEXT),''),' | ') AS selections
        FROM bet_slips s LEFT JOIN bet_legs l ON l.slip_id=s.slip_id GROUP BY s.slip_id ORDER BY s.created_at_utc DESC""", db)


def load_legs(slip_id):
    with connect_db() as db:
        return pd.read_sql_query("SELECT * FROM bet_legs WHERE slip_id=? ORDER BY leg_id", db, params=(slip_id,))


def refresh_slip_status(slip_id):
    with connect_db() as db:
        results = [r[0] for r in db.execute("SELECT result FROM bet_legs WHERE slip_id=?", (slip_id,)).fetchall()]
        status = "Pending" if not results or "Pending" in results else "Lost" if "Lost" in results else "Won" if all(x in {"Won", "Void"} for x in results) else "Settled"
        db.execute("UPDATE bet_slips SET status=? WHERE slip_id=?", (status, slip_id))


with st.spinner("Checking NBA schedule..."):
    schedule_count, schedule_status, schedule_updated = sync_schedule()
games, scoreboard_status, scoreboard_updated = fetch_scoreboard()
odds, odds_status, odds_updated = fetch_betway_totals()
today = now_sast_dt().date()
max_day = today + timedelta(days=30)

st.title("🏀 COURTSIDE AI")
st.caption("NBA intelligence • Fixtures • Live games • Betslip management")
st.markdown(f"### {now_sast()}")

with st.sidebar:
    st.subheader("COURTSIDE AI")
    section = st.radio("Navigation", ["NBA Calendar", "Created Betslips", "Live Dashboard", "Betway Over/Under", "Market Decision", "Model & Data Status"], label_visibility="collapsed")
    st.divider()
    st.caption("NBA DATA SOURCE")
    st.write("SportAPI.ai")
    st.write(schedule_status)
    st.caption(f"Saved upcoming games: {schedule_count}")
    st.caption(f"Last successful sync: {schedule_updated or 'Not synced'}")
    if st.button("Refresh NBA schedule now", use_container_width=True):
        with st.spinner("Retrieving NBA fixtures..."):
            count, message, stamp = sync_schedule(force=True)
        st.success(message) if "Successfully" in message else st.warning(message)
        st.rerun()
    st.divider()
    st.caption(f"Live data: {scoreboard_status}")
    st.caption(f"Odds: {odds_status}")

if section == "NBA Calendar":
    st.header("NBA Calendar — Next 30 Days")
    selected_day = st.date_input("Choose a date", value=today, min_value=today, max_value=max_day)
    day_games = load_schedule(selected_day, selected_day)
    if day_games.empty:
        st.info("No saved fixtures for this date.")
    else:
        for _, game in day_games.iterrows():
            tip = "Time TBD"
            if pd.notna(game.tipoff_utc) and game.tipoff_utc:
                try:
                    tip = datetime.fromisoformat(game.tipoff_utc).astimezone(SAST).strftime("%H:%M SAST")
                except ValueError:
                    pass
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 1, 3])
                c1.markdown(f"**{game.away_team}**")
                c2.markdown(f"**{tip}**")
                c3.markdown(f"**{game.home_team}**")
                st.caption(f"{game.status} • Game ID: {game.event_id}")
    st.divider()
    st.subheader("All Upcoming Fixtures")
    all_games = load_schedule(today, max_day)
    if not all_games.empty:
        view = all_games[["game_date_sast", "tipoff_utc", "away_team", "home_team", "status"]].copy()
        view["tipoff_sast"] = pd.to_datetime(view["tipoff_utc"], utc=True, errors="coerce").dt.tz_convert(SAST).dt.strftime("%H:%M SAST")
        st.dataframe(view[["game_date_sast", "tipoff_sast", "away_team", "home_team", "status"]], use_container_width=True, hide_index=True)
    else:
        st.warning("No upcoming games are saved yet.")

elif section == "Created Betslips":
    st.header("Created Betslips")
    slips = load_slips()
    if slips.empty:
        st.info("No saved betslips yet.")
    else:
        st.dataframe(slips.drop(columns=["slip_id"]), use_container_width=True, hide_index=True)
        slip_id = st.selectbox("Open betslip", slips.slip_id.tolist(), format_func=lambda x: f"{slips.loc[slips.slip_id == x, 'label'].iloc[0]} • {x[:8]}")
        legs = load_legs(slip_id)
        st.dataframe(legs[["away_team", "home_team", "market", "selection", "line", "decimal_odds", "result"]], use_container_width=True, hide_index=True)
        st.subheader("Settle a Selection")
        for _, leg in legs.iterrows():
            with st.expander(f"{leg.away_team} @ {leg.home_team}"):
                outcomes = ["Pending", "Won", "Lost", "Void"]
                current = leg.result if leg.result in outcomes else "Pending"
                result = st.selectbox("Outcome", outcomes, index=outcomes.index(current), key=f"result_{leg.leg_id}")
                c1, c2 = st.columns(2)
                away_score = c1.number_input("Final away score", min_value=0, value=0, key=f"away_{leg.leg_id}")
                home_score = c2.number_input("Final home score", min_value=0, value=0, key=f"home_{leg.leg_id}")
                if st.button("Save result", key=f"settle_{leg.leg_id}"):
                    with connect_db() as db:
                        db.execute("UPDATE bet_legs SET result=?,final_away_score=?,final_home_score=? WHERE leg_id=?", (result, away_score, home_score, int(leg.leg_id)))
                    refresh_slip_status(slip_id)
                    st.success("Result saved.")
                    st.rerun()
    with st.expander("Manually Add Betslip"):
        with st.form("manual_betslip"):
            label = st.text_input("Betslip name")
            bookmaker = st.text_input("Bookmaker", "Betway")
            stake = st.number_input("Stake (ZAR)", min_value=0.0, value=0.0)
            away = st.text_input("Away team")
            home = st.text_input("Home team")
            selection = st.selectbox("Selection", ["Over", "Under"])
            line = st.number_input("Total-points line", value=220.5, step=0.5)
            price = st.number_input("Decimal odds", min_value=1.01, value=1.90, step=0.01)
            if st.form_submit_button("Save betslip"):
                if not label.strip() or not away.strip() or not home.strip():
                    st.error("Enter the slip name and both teams.")
                else:
                    save_slip(label, bookmaker, stake or None, [{"away": away, "home": home, "selection": selection, "line": line, "decimal_odds": price}], "Manually entered")
                    st.success("Betslip saved.")

elif section == "Live Dashboard":
    st.header("Live NBA Dashboard")
    st.caption("Live data is refreshed from SportAPI.ai.")
    if games:
        st.success(f"{len(games)} NBA game(s) currently live.")
        st.dataframe(pd.DataFrame(games), use_container_width=True, hide_index=True)
    else:
        st.info("There are currently no live NBA games, or the live feed is temporarily unavailable.")
    st.caption(scoreboard_status)
    st.subheader("Today's Saved Fixtures")
    today_games = load_schedule(today, today)
    if not today_games.empty:
        st.dataframe(today_games[["away_team", "home_team", "status", "tipoff_utc"]], use_container_width=True, hide_index=True)
    else:
        st.info("No fixtures saved for today.")

elif section == "Betway Over/Under":
    st.header("Betway Over/Under Markets")
    if odds:
        st.dataframe(pd.DataFrame(odds), use_container_width=True, hide_index=True)
        st.info("Confirm market availability and prices with Betway before placing any wager.")
        selected = st.multiselect("Select outcomes to save", list(range(len(odds))), format_func=lambda i: f"{odds[i]['away']} @ {odds[i]['home']} — {odds[i]['selection']} {odds[i]['line']} @ {odds[i]['decimal_odds']:.2f}")
        with st.form("save_provider_slip"):
            label = st.text_input("Betslip name", "NBA totals")
            stake = st.number_input("Stake (optional, ZAR)", min_value=0.0, value=0.0)
            notes = st.text_input("Notes")
            if st.form_submit_button("Save selected markets"):
                if not selected:
                    st.error("Select at least one market.")
                else:
                    save_slip(label, "Betway", stake or None, [{**odds[i], "market": "Full-game total", "model_probability": None} for i in selected], notes)
                    st.success("Betslip saved. Open Created Betslips.")
    else:
        st.warning(odds_status)

elif section == "Market Decision":
    st.header("Market Decision")
    st.warning("The validated Ridge prediction engine is not connected yet.")
    st.caption("Demonstration calculator only. This is not a model prediction.")
    probability = st.number_input("Example probability (%)", min_value=0.1, max_value=99.9, value=60.0) / 100
    price = st.number_input("Decimal odds", min_value=1.01, value=1.90, step=0.01)
    result = market_assessment(probability, price)
    st.metric("Implied probability", f"{result['implied_probability']:.1%}")
    st.metric("Probability edge", f"{result['probability_edge']:+.1%}")
    st.metric("Expected ROI", f"{result['expected_roi']:+.1%}")
    st.write(result["recommendation"], "—", result["reason"])

else:
    st.header("Model & Data Status")
    st.subheader("Data Provider")
    st.success("SportAPI.ai configured as the NBA data source.")
    st.write(f"Schedule: {schedule_status}")
    st.write(f"Live feed: {scoreboard_status}")
    st.write(f"Odds feed: {odds_status}")
    st.write(f"Saved upcoming games: {schedule_count}")
    st.write("Schedule refresh interval: Six hours, with manual refresh available.")
    st.write("Timezone: Africa/Johannesburg (SAST, UTC+2).")
    st.divider()
    st.warning("The historical Ridge prediction engine is not connected. The application does not yet generate validated AI picks.")
