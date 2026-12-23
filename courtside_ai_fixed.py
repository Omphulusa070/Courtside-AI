"""COURTSIDE AI — Streamlit online test build.

SAST is used for all displayed times. The UI reruns every second; external
scoreboard and odds requests are cached to avoid hammering provider APIs.
No sample fixtures, invented odds, or unvalidated model picks are generated.
"""
from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any

import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from courtside_backend import initialize_database, market_assessment, utc_now

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("COURTSIDE_DB_PATH", str(APP_DIR / "courtside_ai.db")))
SAST = ZoneInfo("Africa/Johannesburg")
NBA_SCOREBOARD_URL = (
    "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
)
REQUEST_TIMEOUT = 8

st.set_page_config(page_title="COURTSIDE AI", page_icon="🏀", layout="wide")
initialize_database(DB_PATH)

# Rerun the interface every second. API functions below have independent cache
# windows, so a one-second UI refresh does NOT issue a request every second.
st_autorefresh(interval=1_000, key="courtside_live_refresh")

def now_sast() -> str:
    return datetime.now(SAST).strftime("%A, %d %B %Y • %H:%M:%S SAST")

@st.cache_data(ttl=15, show_spinner=False)
def fetch_scoreboard() -> tuple[list[dict[str, Any]], str, str]:
    try:
        response = requests.get(NBA_SCOREBOARD_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
        raw_games = payload.get("scoreboard", {}).get("games", [])
        games = []
        for game in raw_games:
            away = game.get("awayTeam") or {}
            home = game.get("homeTeam") or {}
            utc_raw = game.get("gameTimeUTC")
            try:
                tip = (
                    datetime.fromisoformat(utc_raw.replace("Z", "+00:00"))
                    .astimezone(SAST).strftime("%d %b %Y, %H:%M SAST")
                    if utc_raw else "Time TBD"
                )
            except (ValueError, AttributeError):
                tip = "Time TBD"
            games.append({
                "event_id": str(game.get("gameId") or ""),
                "away": " ".join(x for x in (away.get("teamCity"), away.get("teamName")) if x),
                "home": " ".join(x for x in (home.get("teamCity"), home.get("teamName")) if x),
                "away_code": away.get("teamTricode", ""),
                "home_code": home.get("teamTricode", ""),
                "status": game.get("gameStatusText", "Unknown"),
                "raw_status": game.get("gameStatus"),
                "away_score": away.get("score"),
                "home_score": home.get("score"),
                "tip_sast": tip,
            })
        return games, "Connected", datetime.now(timezone.utc).isoformat()
    except (requests.RequestException, ValueError, TypeError) as exc:
        return [], f"Unavailable: {exc}", datetime.now(timezone.utc).isoformat()

@st.cache_data(ttl=30, show_spinner=False)
def fetch_betway_totals() -> tuple[list[dict[str, Any]], str, str]:
    """Generic Odds-API-compatible adapter; requires provider URL/key in secrets."""
    url = os.getenv("ODDS_API_URL", "").strip()
    key = os.getenv("ODDS_API_KEY", "").strip()
    if not url or not key:
        return [], "Not configured — add ODDS_API_URL and ODDS_API_KEY in app secrets.", ""
    try:
        response = requests.get(
            url,
            params={"apiKey": key, "bookmakers": "betway", "markets": "totals"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        events = payload if isinstance(payload, list) else payload.get("events", [])
        rows: list[dict[str, Any]] = []
        for event in events:
            for book in event.get("bookmakers", []):
                book_key = str(book.get("key", book.get("title", ""))).lower().replace(" ", "")
                if book_key not in {"betway", "betwaymw"}:
                    continue
                for market in book.get("markets", []):
                    market_key = str(market.get("key", market.get("name", ""))).lower()
                    if market_key not in {"totals", "total", "over/under"}:
                        continue
                    for outcome in market.get("outcomes", []):
                        selection = str(outcome.get("name", "")).strip().title()
                        if selection not in {"Over", "Under"}:
                            continue
                        try:
                            price = float(outcome.get("price", outcome.get("odds")))
                            line = float(outcome.get("point", outcome.get("line")))
                        except (TypeError, ValueError):
                            continue
                        if price <= 1:
                            continue
                        rows.append({
                            "event_id": str(event.get("id", "")),
                            "away": event.get("away_team", event.get("away", "")),
                            "home": event.get("home_team", event.get("home", "")),
                            "commence_time": event.get("commence_time", ""),
                            "bookmaker": book.get("title", "Betway"),
                            "line": line,
                            "selection": selection,
                            "decimal_odds": price,
                            "last_update": market.get("last_update", book.get("last_update", "")),
                        })
        return rows, f"{len(rows)} Betway total selections retrieved", datetime.now(timezone.utc).isoformat()
    except (requests.RequestException, ValueError, TypeError) as exc:
        return [], f"Odds provider error: {exc}", datetime.now(timezone.utc).isoformat()

def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def save_slip(label: str, bookmaker: str, stake: float | None,
              legs: list[dict[str, Any]], notes: str = "") -> str:
    slip_id = str(uuid.uuid4())
    created = utc_now()
    with connect_db() as db:
        db.execute(
            """INSERT INTO bet_slips
            (slip_id,label,bookmaker,created_at_utc,stake,notes)
            VALUES(?,?,?,?,?,?)""",
            (slip_id, label, bookmaker, created, stake, notes),
        )
        for leg in legs:
            db.execute(
                """INSERT INTO bet_legs
                (slip_id,event_id,away_team,home_team,market,selection,line,
                 decimal_odds,model_probability,created_at_utc)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (slip_id, leg.get("event_id"), leg["away"], leg["home"],
                 leg.get("market", "Full-game total"), leg["selection"],
                 leg.get("line"), leg["decimal_odds"],
                 leg.get("model_probability"), created),
            )
    return slip_id

def load_slips() -> pd.DataFrame:
    with connect_db() as db:
        return pd.read_sql_query(
            """SELECT s.slip_id,s.label,s.bookmaker,s.created_at_utc,s.stake,s.status,
            COUNT(l.leg_id) AS legs,
            GROUP_CONCAT(l.away_team || ' @ ' || l.home_team || ': ' ||
            l.selection || ' ' || COALESCE(CAST(l.line AS TEXT),''), ' | ') AS selections
            FROM bet_slips s LEFT JOIN bet_legs l ON l.slip_id=s.slip_id
            GROUP BY s.slip_id ORDER BY s.created_at_utc DESC""", db)

def load_legs(slip_id: str) -> pd.DataFrame:
    with connect_db() as db:
        return pd.read_sql_query(
            "SELECT * FROM bet_legs WHERE slip_id=? ORDER BY leg_id",
            db, params=(slip_id,))

def refresh_slip_status(slip_id: str) -> None:
    with connect_db() as db:
        results = [r[0] for r in db.execute(
            "SELECT result FROM bet_legs WHERE slip_id=?", (slip_id,)).fetchall()]
        status = ("Pending" if not results or "Pending" in results else
                  "Lost" if "Lost" in results else
                  "Won" if all(r in {"Won", "Void"} for r in results) else "Settled")
        db.execute("UPDATE bet_slips SET status=? WHERE slip_id=?", (status, slip_id))

st.title("🏀 COURTSIDE AI")
st.caption("NBA totals • live fixtures • Betway market feed • betslip history")
st.markdown(f"### {now_sast()}")
st.caption("Clock and dashboard refresh every second • scoreboard cache: 15 seconds • odds cache: 30 seconds")

games, scoreboard_status, scoreboard_updated = fetch_scoreboard()
odds, odds_status, odds_updated = fetch_betway_totals()

with st.sidebar:
    st.subheader("Live data status")
    st.write("**NBA scoreboard:**", scoreboard_status)
    st.caption(f"Last checked (UTC): {scoreboard_updated or 'Not checked'}")
    st.write("**Betway odds:**", odds_status)
    st.caption(f"Last checked (UTC): {odds_updated or 'Not checked'}")
    if st.button("Refresh data now", use_container_width=True):
        fetch_scoreboard.clear()
        fetch_betway_totals.clear()
        st.rerun()
    st.divider()
    st.caption("No mock games, fabricated odds or unvalidated picks are substituted.")

t_games, t_markets, t_slips, t_decision, t_status = st.tabs([
    "NBA Games", "Betway Over/Under", "Betslip Tracker",
    "Market Decision", "Model & Data Status"
])

with t_games:
    st.subheader("Today's NBA fixtures and live scores")
    if games:
        df = pd.DataFrame(games)
        st.dataframe(df[["tip_sast", "away", "home", "status", "away_score", "home_score"]],
                     use_container_width=True, hide_index=True)
    else:
        st.warning("No verified fixture data is available right now. The app will retry automatically.")

with t_markets:
    st.subheader("Actual bookmaker totals returned by the connected provider")
    if odds:
        odds_df = pd.DataFrame(odds)
        st.dataframe(odds_df, use_container_width=True, hide_index=True)
        st.info("These are provider-returned market prices, not a guarantee that the same price remains available in your Betway account. Confirm before placing a bet.")
        selected = st.multiselect(
            "Select available outcomes to record",
            options=list(range(len(odds))),
            format_func=lambda i: (
                f"{odds[i]['away']} @ {odds[i]['home']} — "
                f"{odds[i]['selection']} {odds[i]['line']} @ {odds[i]['decimal_odds']:.2f}"
            ),
        )
        with st.form("save_provider_slip"):
            label = st.text_input("Betslip name", "NBA totals")
            stake = st.number_input("Stake (optional, ZAR)", min_value=0.0, value=0.0, step=10.0)
            notes = st.text_input("Notes (optional)")
            submitted = st.form_submit_button("Save selected markets")
            if submitted:
                if not selected:
                    st.error("Select at least one market.")
                else:
                    legs = [{**odds[i], "market": "Full-game total",
                             "model_probability": None} for i in selected]
                    sid = save_slip(label, "Betway", stake or None, legs, notes)
                    st.success(f"Saved betslip {sid[:8]}")
    else:
        st.warning(odds_status)
        st.write("When a supported odds provider is configured, its actual Betway totals will appear here.")

with t_slips:
    st.subheader("Saved, pending and completed betslips")
    slips = load_slips()
    if slips.empty:
        st.info("No betslips saved yet.")
    else:
        st.dataframe(slips.drop(columns=["slip_id"]), use_container_width=True, hide_index=True)
        sid = st.selectbox(
            "Choose betslip",
            slips["slip_id"].tolist(),
            format_func=lambda x: f"{slips.loc[slips.slip_id == x, 'label'].iloc[0]} • {x[:8]}",
        )
        legs = load_legs(sid)
        st.dataframe(legs[["away_team", "home_team", "selection", "line",
                           "decimal_odds", "result"]], use_container_width=True, hide_index=True)
        st.markdown("#### Settle a selection")
        for _, leg in legs.iterrows():
            with st.expander(f"{leg['away_team']} @ {leg['home_team']} — {leg['selection']} {leg['line']}"):
                result = st.selectbox(
                    "Outcome", ["Pending", "Won", "Lost", "Void"],
                    index=["Pending", "Won", "Lost", "Void"].index(leg["result"]),
                    key=f"res_{leg['leg_id']}",
                )
                c1, c2 = st.columns(2)
                away_score = c1.number_input("Final away score", min_value=0,
                    value=int(leg["final_away_score"] or 0), key=f"away_{leg['leg_id']}")
                home_score = c2.number_input("Final home score", min_value=0,
                    value=int(leg["final_home_score"] or 0), key=f"home_{leg['leg_id']}")
                if st.button("Save result", key=f"save_{leg['leg_id']}"):
                    with connect_db() as db:
                        db.execute(
                            """UPDATE bet_legs SET result=?,final_away_score=?,
                            final_home_score=? WHERE leg_id=?""",
                            (result, away_score, home_score, int(leg["leg_id"])),
                        )
                    refresh_slip_status(sid)
                    st.success("Result saved.")
                    st.rerun()
    with st.expander("Manually record a betslip"):
        with st.form("manual_betslip"):
            label = st.text_input("Slip name", key="manual_label")
            bookmaker = st.text_input("Bookmaker", "Betway", key="manual_book")
            stake = st.number_input("Stake in ZAR", min_value=0.0, value=0.0, step=10.0)
            away = st.text_input("Away team")
            home = st.text_input("Home team")
            selection = st.selectbox("Selection", ["Over", "Under"])
            line = st.number_input("Total-points line", value=220.5, step=0.5)
            price = st.number_input("Decimal odds", min_value=1.01, value=1.90, step=0.01)
            if st.form_submit_button("Save manual betslip"):
                if not label.strip() or not away.strip() or not home.strip():
                    st.error("Enter the slip name and both teams.")
                else:
                    sid = save_slip(label, bookmaker, stake or None, [{
                        "away": away, "home": home, "selection": selection,
                        "line": line, "decimal_odds": price,
                        "market": "Full-game total", "model_probability": None,
                    }], "Manually entered")
                    st.success(f"Saved betslip {sid[:8]}")

with t_decision:
    st.subheader("Best market assessment")
    st.warning("Automated Over/Under recommendations remain disabled until the validated historical prediction engine is connected.")
    st.write("The app will only compare a model probability with a bookmaker line when both refer to the exact same game, total line and market.")
    st.markdown("#### Test the value calculation with a probability you supply")
    st.caption("This is a calculator demonstration, not a Courtside AI prediction.")
    probability = st.number_input("Example model probability (%)", min_value=0.1, max_value=99.9, value=60.0) / 100
    price = st.number_input("Example decimal odds", min_value=1.01, value=1.90, step=0.01, key="decision_price")
    result = market_assessment(probability, price)
    st.metric("Implied probability", f"{result['implied_probability']:.1%}")
    st.metric("Probability edge", f"{result['probability_edge']:+.1%}")
    st.metric("Expected ROI per unit stake", f"{result['expected_roi']:+.1%}")
    st.write("**Illustrative assessment:**", result["recommendation"], "—", result["reason"])

with t_status:
    st.subheader("Engine readiness")
    st.error("Prediction engine not yet connected — no automatic pick is issued.")
    st.write("This build is an online-running dashboard and betslip tracker. It does not contain the validated Ridge model, historical feature pipeline or verified current team ratings.")
    st.write("The previous scripts' hard-coded team metrics, manually adjustable standard deviations and static backtest percentages are not accepted as validated production evidence.")
    st.write("Next integration requires the Ridge model code, historical feature data and the relevant experiment outputs.")
    st.markdown("**Timezone:** `Africa/Johannesburg` (SAST / UTC+2)")
    st.markdown("**Refresh:** user interface every 1 second; NBA scoreboard every 15 seconds; odds feed every 30 seconds.")
