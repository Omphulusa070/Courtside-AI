"""COURTSIDE AI — NBA data powered by SportAPI.ai."""

from __future__ import annotations

import os
import sqlite3
import uuid
import hashlib
import math
import json

from datetime import datetime, timezone, timedelta, date
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import numpy as np
import streamlit as st

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from streamlit_autorefresh import st_autorefresh

from courtside_backend import (
    initialize_database,
    market_assessment,
    utc_now,
)


# ============================================================
# CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent

DB_PATH = Path(
    os.getenv(
        "COURTSIDE_DB_PATH",
        str(APP_DIR / "courtside_ai.db"),
    )
)

SAST = ZoneInfo("Africa/Johannesburg")

API_BASE = "https://sportapi.ai/api"
REQUEST_TIMEOUT = 20

SCHEDULE_REFRESH_HOURS = 6
HISTORY_REFRESH_HOURS = 24

MODEL_LOOKBACK_DAYS = 730

ODDS_API_URL = (
    "https://api.the-odds-api.com/v4/sports/"
    "basketball_nba/odds"
)

ALGORITHM_VERSION = "betway-rtp-rules-v1"


st.set_page_config(
    page_title="COURTSIDE AI",
    page_icon="🏀",
    layout="wide",
)

initialize_database(DB_PATH)

# The interface clock refreshes every second.
# Cached data prevents every refresh from retraining the model.
st_autorefresh(
    interval=1000,
    key="courtside_refresh",
)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def secret_value(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""

    return str(value or os.getenv(name, "")).strip()


def now_sast_dt() -> datetime:
    return datetime.now(SAST)


def now_sast() -> str:
    return now_sast_dt().strftime(
        "%A, %d %B %Y • %H:%M:%S SAST"
    )


def connect_db():
    conn = sqlite3.connect(
        DB_PATH,
        timeout=30,
    )

    conn.execute("PRAGMA foreign_keys=ON")

    return conn


def team_key(name) -> str:
    return "".join(
        ch
        for ch in str(name).lower()
        if ch.isalnum()
    )


def api_headers() -> dict:
    key = secret_value("SPORTAPI_KEY")

    if not key:
        raise ValueError(
            "SPORTAPI_KEY is missing from Streamlit Secrets."
        )

    return {
        "X-Api-Key": key,
        "Accept": "application/json",
    }


def api_get(endpoint: str, params: dict | None = None) -> dict:
    response = requests.get(
        f"{API_BASE}{endpoint}",
        headers=api_headers(),
        params=params or {},
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    payload = response.json()

    if not isinstance(payload, dict):
        raise ValueError(
            "SportAPI returned an unexpected response."
        )

    if payload.get("success") is False:
        raise ValueError(
            payload.get(
                "error",
                "SportAPI request failed.",
            )
        )

    return payload


# ============================================================
# NBA SCHEDULE
# ============================================================

def schedule_is_stale() -> bool:
    with connect_db() as db:
        row = db.execute(
            """
            SELECT last_success_utc
            FROM data_sync
            WHERE data_key='nba_schedule'
            """
        ).fetchone()

        count = db.execute(
            "SELECT COUNT(*) FROM schedule_games"
        ).fetchone()[0]

    if not row or count == 0:
        return True

    try:
        last = datetime.fromisoformat(row[0])

        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)

        return (
            datetime.now(timezone.utc) - last
            >= timedelta(hours=SCHEDULE_REFRESH_HOURS)
        )

    except ValueError:
        return True


def sync_schedule(force: bool = False):
    today = now_sast_dt().date()
    end = today + timedelta(days=30)

    if not force and not schedule_is_stale():

        with connect_db() as db:
            count = db.execute(
                """
                SELECT COUNT(*)
                FROM schedule_games
                WHERE game_date_sast BETWEEN ? AND ?
                """,
                (
                    today.isoformat(),
                    end.isoformat(),
                ),
            ).fetchone()[0]

            stamp = db.execute(
                """
                SELECT last_success_utc
                FROM data_sync
                WHERE data_key='nba_schedule'
                """
            ).fetchone()

        return (
            count,
            "Using saved SportAPI schedule.",
            stamp[0] if stamp else "",
        )

    try:
        payload = api_get(
            "/basketball/leagues/nba/games",
            {
                "status": "scheduled",
                "limit": 200,
            },
        )

        records = payload.get("data", [])

        if not isinstance(records, list):
            raise ValueError(
                "Unexpected schedule data format."
            )

        parsed = []

        for game in records:

            home = game.get("home") or {}
            away = game.get("away") or {}

            start = game.get("start")

            if not start:
                continue

            tip = datetime.fromisoformat(
                start.replace("Z", "+00:00")
            )

            if tip.tzinfo is None:
                tip = tip.replace(tzinfo=timezone.utc)

            local_date = tip.astimezone(SAST).date()

            if not today <= local_date <= end:
                continue

            game_id = str(game.get("id") or "")

            if not game_id:
                continue

            parsed.append(
                {
                    "event_id": game_id,
                    "game_date_sast": local_date.isoformat(),
                    "tipoff_utc": tip.astimezone(
                        timezone.utc
                    ).isoformat(),
                    "away_team": away.get(
                        "name",
                        "Unknown",
                    ),
                    "home_team": home.get(
                        "name",
                        "Unknown",
                    ),
                    "away_code": away.get("abbreviation"),
                    "home_code": home.get("abbreviation"),
                    "status": game.get(
                        "status",
                        "Scheduled",
                    ),
                    "raw_status": None,
                    "away_score": away.get("score"),
                    "home_score": home.get("score"),
                    "season": str(
                        game.get("season") or ""
                    ),
                }
            )

        if not parsed:
            raise ValueError(
                "SportAPI returned no upcoming fixtures "
                "within the next 30 days. Existing saved "
                "fixtures were preserved."
            )

        stamp = utc_now()

        with connect_db() as db:

            db.executemany(
                """
                INSERT INTO schedule_games (
                    event_id,
                    game_date_sast,
                    tipoff_utc,
                    away_team,
                    home_team,
                    away_code,
                    home_code,
                    status,
                    raw_status,
                    away_score,
                    home_score,
                    season,
                    source_updated_utc
                )
                VALUES (
                    :event_id,
                    :game_date_sast,
                    :tipoff_utc,
                    :away_team,
                    :home_team,
                    :away_code,
                    :home_code,
                    :status,
                    :raw_status,
                    :away_score,
                    :home_score,
                    :season,
                    :source_updated_utc
                )
                ON CONFLICT(event_id) DO UPDATE SET
                    game_date_sast=excluded.game_date_sast,
                    tipoff_utc=excluded.tipoff_utc,
                    away_team=excluded.away_team,
                    home_team=excluded.home_team,
                    away_code=excluded.away_code,
                    home_code=excluded.home_code,
                    status=excluded.status,
                    raw_status=excluded.raw_status,
                    away_score=excluded.away_score,
                    home_score=excluded.home_score,
                    season=excluded.season,
                    source_updated_utc=excluded.source_updated_utc
                """,
                [
                    {
                        **game,
                        "source_updated_utc": stamp,
                    }
                    for game in parsed
                ],
            )

            db.execute(
                """
                INSERT INTO data_sync (
                    data_key,
                    last_success_utc,
                    source,
                    record_count
                )
                VALUES (
                    'nba_schedule',
                    ?,
                    'SportAPI.ai',
                    ?
                )
                ON CONFLICT(data_key) DO UPDATE SET
                    last_success_utc=excluded.last_success_utc,
                    source=excluded.source,
                    record_count=excluded.record_count
                """,
                (stamp, len(parsed)),
            )

            db.execute(
                """
                DELETE FROM schedule_games
                WHERE game_date_sast < ?
                """,
                (today.isoformat(),),
            )

        return (
            len(parsed),
            f"Successfully updated from SportAPI.ai: "
            f"{len(parsed)} upcoming games.",
            stamp,
        )

    except (
        requests.RequestException,
        ValueError,
        TypeError,
        KeyError,
    ) as error:

        with connect_db() as db:
            count = db.execute(
                """
                SELECT COUNT(*)
                FROM schedule_games
                WHERE game_date_sast BETWEEN ? AND ?
                """,
                (
                    today.isoformat(),
                    end.isoformat(),
                ),
            ).fetchone()[0]

            stamp = db.execute(
                """
                SELECT last_success_utc
                FROM data_sync
                WHERE data_key='nba_schedule'
                """
            ).fetchone()

        return (
            count,
            f"SportAPI schedule error: {error}. "
            "Showing previously saved fixtures.",
            stamp[0] if stamp else "",
        )


def load_schedule(start: date, end: date) -> pd.DataFrame:

    with connect_db() as db:
        return pd.read_sql_query(
            """
            SELECT *
            FROM schedule_games
            WHERE game_date_sast BETWEEN ? AND ?
            ORDER BY game_date_sast, tipoff_utc
            """,
            db,
            params=(
                start.isoformat(),
                end.isoformat(),
            ),
        )


# ============================================================
# LIVE SCOREBOARD
# ============================================================

@st.cache_data(ttl=60, show_spinner=False)
def fetch_scoreboard():

    try:
        payload = api_get(
            "/basketball/games/live",
            {"league": "nba"},
        )

        records = payload.get("data", [])
        games = []

        for game in records:

            home = game.get("home") or {}
            away = game.get("away") or {}

            games.append(
                {
                    "Game ID": game.get("id"),
                    "Away Team": away.get("name"),
                    "Away Score": away.get("score"),
                    "Home Team": home.get("name"),
                    "Home Score": home.get("score"),
                    "Period": game.get("status"),
                    "Clock": game.get("clock") or "—",
                    "Season": game.get("season"),
                }
            )

        return (
            games,
            "Connected to SportAPI.ai",
            utc_now(),
        )

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ) as error:

        return (
            [],
            f"Live data unavailable: {error}",
            utc_now(),
        )


# ============================================================
# BETWAY ODDS
# ============================================================

@st.cache_data(ttl=300, show_spinner=False)
def fetch_betway_totals():

    key = secret_value("ODDS_API_KEY")

    if not key:
        return (
            [],
            "The Odds API key is missing. "
            "Add ODDS_API_KEY to Streamlit Secrets.",
            "",
        )

    try:
        response = requests.get(
            ODDS_API_URL,
            headers={"Accept": "application/json"},
            params={
                "apiKey": key,
                "regions": "uk",
                "markets": "totals",
                "oddsFormat": "decimal",
            },
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, list):
            raise ValueError(
                "Unexpected odds response format."
            )

        rows = []
        betway_events = 0

        for event in payload:

            for bookmaker in event.get("bookmakers", []):

                if (
                    str(bookmaker.get("key", "")).lower()
                    != "betway"
                ):
                    continue

                betway_events += 1

                for market in bookmaker.get("markets", []):

                    if market.get("key") != "totals":
                        continue

                    for outcome in market.get("outcomes", []):

                        if outcome.get("name") not in (
                            "Over",
                            "Under",
                        ):
                            continue

                        try:
                            price = float(outcome["price"])
                            line = float(outcome["point"])
                        except (
                            KeyError,
                            TypeError,
                            ValueError,
                        ):
                            continue

                        if (
                            not math.isfinite(price)
                            or not math.isfinite(line)
                            or price <= 1.0
                        ):
                            continue

                        rows.append(
                            {
                                "event_id": str(
                                    event.get("id", "")
                                ),
                                "away": event.get(
                                    "away_team",
                                    "",
                                ),
                                "home": event.get(
                                    "home_team",
                                    "",
                                ),
                                "selection": outcome["name"],
                                "line": line,
                                "decimal_odds": price,
                                "bookmaker": "Betway",
                                "commence_time": event.get(
                                    "commence_time",
                                    "",
                                ),
                            }
                        )

        if not rows:
            return (
                [],
                "Odds API connected, but Betway has no "
                "NBA totals markets in the UK region "
                "right now.",
                utc_now(),
            )

        return (
            rows,
            f"Betway totals retrieved for "
            f"{betway_events} game(s): {len(rows)} selections.",
            utc_now(),
        )

    except requests.HTTPError as error:

        detail = (
            error.response.text[:300]
            if error.response is not None
            else str(error)
        )

        return (
            [],
            f"Odds API HTTP error: {detail}",
            utc_now(),
        )

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ) as error:

        return (
            [],
            f"Odds provider error: {error}",
            utc_now(),
        )


# ============================================================
# HISTORICAL NBA DATA
# ============================================================

def history_is_stale() -> bool:

    with connect_db() as db:

        row = db.execute(
            """
            SELECT last_success_utc
            FROM data_sync
            WHERE data_key='nba_history'
            """
        ).fetchone()

        attempt = db.execute(
            """
            SELECT last_success_utc
            FROM data_sync
            WHERE data_key='nba_history_attempt'
            """
        ).fetchone()

        count = db.execute(
            "SELECT COUNT(*) FROM historical_games"
        ).fetchone()[0]

    if count >= 150 and row:

        try:
            stamp = datetime.fromisoformat(row[0])

            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)

            return (
                datetime.now(timezone.utc) - stamp
                >= timedelta(hours=HISTORY_REFRESH_HOURS)
            )

        except ValueError:
            return True

    if attempt:

        try:
            last_attempt = datetime.fromisoformat(
                attempt[0]
            )

            if last_attempt.tzinfo is None:
                last_attempt = last_attempt.replace(
                    tzinfo=timezone.utc
                )

            if (
                datetime.now(timezone.utc) - last_attempt
                < timedelta(hours=6)
            ):
                return False

        except ValueError:
            pass

    return True


def sync_historical_games(force: bool = False):

    cutoff = (
        now_sast_dt().date()
        - timedelta(days=MODEL_LOOKBACK_DAYS)
    ).isoformat()

    if not force and not history_is_stale():

        with connect_db() as db:

            count = db.execute(
                """
                SELECT COUNT(*)
                FROM historical_games
                WHERE substr(start_utc,1,10)>=?
                """,
                (cutoff,),
            ).fetchone()[0]

            stamp = db.execute(
                """
                SELECT last_success_utc
                FROM data_sync
                WHERE data_key='nba_history'
                """
            ).fetchone()

        return (
            count,
            "Using saved historical NBA results.",
            stamp[0] if stamp else "",
        )

    try:

        league = api_get(
            "/basketball/leagues/nba"
        ).get("data", {})

        teams = league.get("teams", [])

        if not teams:
            raise ValueError(
                "SportAPI did not return NBA team IDs."
            )

        collected = {}
        failures = []

        for team in teams:

            team_id = team.get("id")

            if not team_id:
                continue

            try:

                result = api_get(
                    f"/basketball/teams/{team_id}/games",
                    {
                        "league": "nba",
                        "limit": 200,
                    },
                )

                for game in result.get("data", []):

                    home = game.get("home") or {}
                    away = game.get("away") or {}

                    if str(
                        game.get("status", "")
                    ).upper() not in {"FT", "AOT"}:
                        continue

                    if game.get("stage") not in {
                        "regular",
                        "playoffs",
                        None,
                    }:
                        continue

                    if (
                        not game.get("start")
                        or home.get("score") is None
                        or away.get("score") is None
                    ):
                        continue

                    try:
                        tip = datetime.fromisoformat(
                            game["start"].replace(
                                "Z",
                                "+00:00",
                            )
                        )

                        hs = float(home["score"])
                        aws = float(away["score"])

                        hid = int(home["id"])
                        aid = int(away["id"])

                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                    ):
                        continue

                    if tip.date().isoformat() < cutoff:
                        continue

                    game_id = str(game.get("id") or "")

                    if not game_id:
                        continue

                    collected[game_id] = {
                        "event_id": game_id,
                        "start_utc": tip.astimezone(
                            timezone.utc
                        ).isoformat(),
                        "season": str(
                            game.get("season") or ""
                        ),
                        "stage": str(
                            game.get("stage") or "regular"
                        ),
                        "home_id": hid,
                        "away_id": aid,
                        "home_team": home.get(
                            "name",
                            "Unknown",
                        ),
                        "away_team": away.get(
                            "name",
                            "Unknown",
                        ),
                        "home_score": hs,
                        "away_score": aws,
                    }

            except (
                requests.RequestException,
                ValueError,
                TypeError,
            ) as error:

                failures.append(
                    f"{team.get('name', team_id)}: {error}"
                )

        if len(collected) < 150:

            raise ValueError(
                f"Only {len(collected)} historical games "
                "retrieved; at least 150 are required. "
                + "; ".join(failures[:3])
            )

        stamp = utc_now()

        with connect_db() as db:

            db.executemany(
                """
                INSERT INTO historical_games (
                    event_id,
                    start_utc,
                    season,
                    stage,
                    home_id,
                    away_id,
                    home_team,
                    away_team,
                    home_score,
                    away_score,
                    source_updated_utc
                )
                VALUES (
                    :event_id,
                    :start_utc,
                    :season,
                    :stage,
                    :home_id,
                    :away_id,
                    :home_team,
                    :away_team,
                    :home_score,
                    :away_score,
                    :source_updated_utc
                )
                ON CONFLICT(event_id) DO UPDATE SET
                    start_utc=excluded.start_utc,
                    season=excluded.season,
                    stage=excluded.stage,
                    home_id=excluded.home_id,
                    away_id=excluded.away_id,
                    home_team=excluded.home_team,
                    away_team=excluded.away_team,
                    home_score=excluded.home_score,
                    away_score=excluded.away_score,
                    source_updated_utc=excluded.source_updated_utc
                """,
                [
                    {
                        **game,
                        "source_updated_utc": stamp,
                    }
                    for game in collected.values()
                ],
            )

            db.execute(
                """
                INSERT INTO data_sync (
                    data_key,
                    last_success_utc,
                    source,
                    record_count
                )
                VALUES (
                    'nba_history',
                    ?,
                    'SportAPI.ai',
                    ?
                )
                ON CONFLICT(data_key) DO UPDATE SET
                    last_success_utc=excluded.last_success_utc,
                    source=excluded.source,
                    record_count=excluded.record_count
                """,
                (stamp, len(collected)),
            )

        note = (
            f"Retrieved {len(collected)} historical NBA "
            f"games across {len(teams)} teams."
        )

        if failures:
            note += (
                f" {len(failures)} team request(s) failed."
            )

        return len(collected), note, stamp

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ) as error:

        with connect_db() as db:

            count = db.execute(
                """
                SELECT COUNT(*)
                FROM historical_games
                WHERE substr(start_utc,1,10)>=?
                """,
                (cutoff,),
            ).fetchone()[0]

            stamp = db.execute(
                """
                SELECT last_success_utc
                FROM data_sync
                WHERE data_key='nba_history'
                """
            ).fetchone()

            db.execute(
                """
                INSERT INTO data_sync (
                    data_key,
                    last_success_utc,
                    source,
                    record_count
                )
                VALUES (
                    'nba_history_attempt',
                    ?,
                    'SportAPI.ai',
                    ?
                )
                ON CONFLICT(data_key) DO UPDATE SET
                    last_success_utc=excluded.last_success_utc,
                    source=excluded.source,
                    record_count=excluded.record_count
                """,
                (utc_now(), count),
            )

        return (
            count,
            f"Historical data error: {error}",
            stamp[0] if stamp else "",
        )


# ============================================================
# RIDGE MODEL
# ============================================================

def build_training_rows(history):

    histories = {}
    rows = []

    for game in history:

        try:
            dt = datetime.fromisoformat(
                game["start_utc"].replace("Z", "+00:00")
            )

            hid = int(game["home_id"])
            aid = int(game["away_id"])

            hp = float(game["home_score"])
            ap = float(game["away_score"])

        except (
            ValueError,
            TypeError,
            KeyError,
        ):
            continue

        hh = histories.get(hid, [])
        ah = histories.get(aid, [])

        if len(hh) >= 5 and len(ah) >= 5:

            hlast = hh[-10:]
            alast = ah[-10:]

            hrest = min(
                10.0,
                max(
                    0.0,
                    (dt.date() - hlast[-1][0]).days,
                ),
            )

            arest = min(
                10.0,
                max(
                    0.0,
                    (dt.date() - alast[-1][0]).days,
                ),
            )

            features = [
                np.mean([x[1] for x in hlast]),
                np.mean([x[2] for x in hlast]),
                np.mean([x[1] for x in alast]),
                np.mean([x[2] for x in alast]),
                hrest,
                arest,
            ]

            rows.append(
                (
                    dt,
                    features,
                    hp + ap,
                )
            )

        histories.setdefault(hid, []).append(
            (dt.date(), hp, ap)
        )

        histories.setdefault(aid, []).append(
            (dt.date(), ap, hp)
        )

    return rows, histories


def train_ridge_model():

    with connect_db() as db:

        history = pd.read_sql_query(
            """
            SELECT *
            FROM historical_games
            ORDER BY start_utc
            """,
            db,
        ).to_dict("records")

    rows, team_history = build_training_rows(history)

    if len(rows) < 150:

        return (
            None,
            team_history,
            {
                "status": (
                    f"Not enough history: {len(rows)} "
                    "training examples (need 150)."
                ),
                "games": len(history),
                "training_rows": len(rows),
            },
        )

    X = np.asarray(
        [row[1] for row in rows],
        dtype=float,
    )

    y = np.asarray(
        [row[2] for row in rows],
        dtype=float,
    )

    # Chronological validation.
    # No random split and no parameter tuning on holdout.
    split = max(
        100,
        int(len(X) * 0.8),
    )

    split = min(
        split,
        len(X) - 20,
    )

    validation = Ridge(
        alpha=12.0
    ).fit(
        X[:split],
        y[:split],
    )

    validation_pred = validation.predict(
        X[split:]
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y[split:],
                validation_pred,
            )
        )
    )

    residual_sd = float(
        np.std(
            y[split:] - validation_pred,
            ddof=1,
        )
    )

    # Final operational model uses all available historical rows.
    # The chronological validation result remains separately reported.
    model = Ridge(
        alpha=12.0
    ).fit(
        X,
        y,
    )

    return (
        (model, residual_sd),
        team_history,
        {
            "status": "Ridge model trained.",
            "games": len(history),
            "training_rows": len(rows),
            "rmse": rmse,
            "residual_sd": residual_sd,
            "validation_games": len(y) - split,
        },
    )


@st.cache_data(
    ttl=3600,
    show_spinner=False,
)
def cached_ridge_training(
    history_count,
    latest_update,
):
    """
    Train once for a given historical database version.

    The cache key changes when the history count or latest
    database update timestamp changes.
    """
    return train_ridge_model()


def predict_total(
    model_bundle,
    team_history,
    home_id,
    away_id,
    tipoff_utc,
):

    if not model_bundle:
        return None

    hh = team_history.get(int(home_id), [])
    ah = team_history.get(int(away_id), [])

    if len(hh) < 5 or len(ah) < 5:
        return None

    dt = datetime.fromisoformat(
        str(tipoff_utc).replace("Z", "+00:00")
    )

    hlast = hh[-10:]
    alast = ah[-10:]

    hrest = min(
        10.0,
        max(
            0.0,
            (dt.date() - hlast[-1][0]).days,
        ),
    )

    arest = min(
        10.0,
        max(
            0.0,
            (dt.date() - alast[-1][0]).days,
        ),
    )

    features = np.asarray(
        [[
            np.mean([x[1] for x in hlast]),
            np.mean([x[2] for x in hlast]),
            np.mean([x[1] for x in alast]),
            np.mean([x[2] for x in alast]),
            hrest,
            arest,
        ]],
        dtype=float,
    )

    prediction = float(
        model_bundle[0].predict(features)[0]
    )

    return max(
        170.0,
        min(280.0, prediction),
    )


def build_game_predictions(
    schedule_df,
    model_bundle,
    team_history,
):

    result = {}

    with connect_db() as db:

        rows = db.execute(
            """
            SELECT
                home_id,
                away_id,
                home_team,
                away_team
            FROM historical_games
            """
        ).fetchall()

    team_ids = {}

    for hid, aid, home_name, away_name in rows:

        team_ids[team_key(home_name)] = int(hid)
        team_ids[team_key(away_name)] = int(aid)

    for _, game in schedule_df.iterrows():

        hid = team_ids.get(
            team_key(game.home_team)
        )

        aid = team_ids.get(
            team_key(game.away_team)
        )

        if hid is None or aid is None:
            continue

        total = predict_total(
            model_bundle,
            team_history,
            hid,
            aid,
            game.tipoff_utc,
        )

        if total is not None:

            result[
                (
                    team_key(game.away_team),
                    team_key(game.home_team),
                )
            ] = total

    return result


def normal_cdf(value):
    return 0.5 * (
        1.0 + math.erf(
            value / math.sqrt(2.0)
        )
    )


def add_model_probabilities(
    odds_rows,
    predictions,
    model_info,
):

    output = []

    sd = max(
        8.0,
        float(
            model_info.get(
                "residual_sd",
                15.0,
            )
        ),
    )

    for row in odds_rows:

        key = (
            team_key(row.get("away", "")),
            team_key(row.get("home", "")),
        )

        prediction = predictions.get(key)

        item = dict(row)
        item["projected_total"] = prediction

        if prediction is not None:

            p_over = 1.0 - normal_cdf(
                (
                    float(row["line"]) - prediction
                ) / sd
            )

            probability = (
                p_over
                if row["selection"] == "Over"
                else 1.0 - p_over
            )

            assessment = market_assessment(
                probability,
                float(row["decimal_odds"]),
            )

            item.update(
                {
                    "model_probability": probability,
                    "edge": assessment["probability_edge"],
                    "expected_roi": assessment["expected_roi"],
                    "recommendation": assessment["recommendation"],
                }
            )

        else:

            item.update(
                {
                    "model_probability": None,
                    "edge": None,
                    "expected_roi": None,
                    "recommendation": "NO MODEL DATA",
                }
            )

        output.append(item)

    return output


# ============================================================
# AGREED BETWAY RTP SELECTION ALGORITHM
# ============================================================

def select_betway_total(rtp, betway_rows):
    """
    Deterministic selection rules agreed for COURTSIDE AI.

    Rule 1:
        RTP < 219.5:
        choose the greatest available Under line.
        If none exists, no selection.

    Rule 2:
        Otherwise choose the smallest Under strictly
        greater than RTP + 10.

    Rule 3:
        If no qualifying Under exists, choose the greatest
        Over strictly less than RTP - 10.

    Rule 4:
        If neither threshold selection exists and RTP > 229.5,
        choose the lowest available Over.

    Rule 5:
        Otherwise choose the greatest available Under.

    No bookmaker other than Betway is used.
    """

    valid_rows = []

    for row in betway_rows:

        try:
            selection = str(
                row.get("selection", "")
            )

            line = float(
                row.get("line")
            )

        except (
            TypeError,
            ValueError,
        ):
            continue

        if (
            selection not in {"Over", "Under"}
            or not math.isfinite(line)
        ):
            continue

        valid_rows.append(
            {
                **row,
                "selection": selection,
                "line": line,
            }
        )

    if not valid_rows:

        return {
            "status": "BETWAY_UNAVAILABLE",
            "selection": None,
            "line": None,
            "rule": None,
        }

    try:
        rtp = float(rtp)

        if not math.isfinite(rtp):
            raise ValueError

    except (
        TypeError,
        ValueError,
    ):

        return {
            "status": "RTP_UNAVAILABLE",
            "selection": None,
            "line": None,
            "rule": None,
        }

    unders = sorted(
        {
            row["line"]
            for row in valid_rows
            if row["selection"] == "Under"
        }
    )

    overs = sorted(
        {
            row["line"]
            for row in valid_rows
            if row["selection"] == "Over"
        }
    )

    # Rule 1.
    if rtp < 219.5:

        if unders:

            return {
                "status": "PICK",
                "selection": "Under",
                "line": max(unders),
                "rule": "LOW_RTP_HIGHEST_UNDER",
            }

        return {
            "status": "NO_ELIGIBLE_SELECTION",
            "selection": None,
            "line": None,
            "rule": None,
        }

    # Rule 2.
    qualifying_unders = [
        line
        for line in unders
        if line > rtp + 10
    ]

    if qualifying_unders:

        return {
            "status": "PICK",
            "selection": "Under",
            "line": min(qualifying_unders),
            "rule": "UNDER_ABOVE_RTP_PLUS_10",
        }

    # Rule 3.
    qualifying_overs = [
        line
        for line in overs
        if line < rtp - 10
    ]

    if qualifying_overs:

        return {
            "status": "PICK",
            "selection": "Over",
            "line": max(qualifying_overs),
            "rule": "OVER_BELOW_RTP_MINUS_10",
        }

    # Rule 4.
    if rtp > 229.5:

        if overs:

            return {
                "status": "PICK",
                "selection": "Over",
                "line": min(overs),
                "rule": "HIGH_RTP_LOWEST_OVER",
            }

        return {
            "status": "NO_ELIGIBLE_SELECTION",
            "selection": None,
            "line": None,
            "rule": None,
        }

    # Rule 5.
    if unders:

        return {
            "status": "PICK",
            "selection": "Under",
            "line": max(unders),
            "rule": "DEFAULT_HIGHEST_UNDER",
        }

    return {
        "status": "NO_ELIGIBLE_SELECTION",
        "selection": None,
        "line": None,
        "rule": None,
    }


# ============================================================
# ALGORITHM AUDIT LOG
# ============================================================

def record_algorithm_result(pick):

    available = sorted(
        {
            (
                row["selection"],
                float(row["line"]),
            )
            for row in pick["markets"]
        }
    )

    available_json = json.dumps(
        [
            {
                "selection": selection,
                "line": line,
            }
            for selection, line in available
        ],
        sort_keys=True,
    )

    payload = {
        "event_id": pick["event_id"],
        "rtp": pick["rtp"],
        "available": available_json,
        "selection": pick["selection"],
        "line": pick["line"],
        "rule": pick["rule"],
        "status": pick["status"],
        "version": ALGORITHM_VERSION,
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    with connect_db() as db:

        db.execute(
            """
            INSERT OR IGNORE INTO algorithm_selections (
                fingerprint,
                event_id,
                away_team,
                home_team,
                rtp,
                available_lines,
                selection,
                selected_line,
                applied_rule,
                status,
                algorithm_version,
                created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fingerprint,
                pick["event_id"],
                pick["away"],
                pick["home"],
                pick["rtp"],
                available_json,
                pick["selection"],
                pick["line"],
                pick["rule"],
                pick["status"],
                ALGORITHM_VERSION,
                utc_now(),
            ),
        )


def build_algorithm_picks(
    schedule_df,
    odds_rows,
    predictions,
):

    results = {}

    for _, game in schedule_df.iterrows():

        away = str(game.away_team)
        home = str(game.home_team)

        key = (
            team_key(away),
            team_key(home),
        )

        rtp = predictions.get(key)

        markets = [
            row
            for row in odds_rows
            if (
                team_key(row.get("away", "")) == key[0]
                and team_key(row.get("home", "")) == key[1]
            )
        ]

        decision = select_betway_total(
            rtp,
            markets,
        )

        pick = {
            **decision,
            "rtp": rtp,
            "event_id": str(game.event_id),
            "away": away,
            "home": home,
            "markets": markets,
        }

        results[key] = pick

        record_algorithm_result(pick)

    return results


def count_algorithm_audits():

    with connect_db() as db:
        return db.execute(
            """
            SELECT COUNT(*)
            FROM algorithm_selections
            """
        ).fetchone()[0]


# ============================================================
# BETSLIP STORAGE
# ============================================================

def save_slip(
    label,
    bookmaker,
    stake,
    legs,
    notes="",
):

    if not str(label).strip():
        raise ValueError("Betslip name cannot be empty.")

    if not str(bookmaker).strip():
        raise ValueError("Bookmaker cannot be empty.")

    if not legs:
        raise ValueError("A betslip must contain at least one selection.")

    slip_id = str(uuid.uuid4())
    created = utc_now()

    with connect_db() as db:

        db.execute(
            """
            INSERT INTO bet_slips (
                slip_id,
                label,
                bookmaker,
                created_at_utc,
                stake,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                slip_id,
                str(label).strip(),
                str(bookmaker).strip(),
                created,
                stake,
                notes,
            ),
        )

        for leg in legs:

            selection = str(
                leg.get("selection", "")
            )

            if selection not in {"Over", "Under"}:
                raise ValueError(
                    "Each selection must be Over or Under."
                )

            odds = float(
                leg["decimal_odds"]
            )

            if not math.isfinite(odds) or odds <= 1.0:
                raise ValueError(
                    "Decimal odds must be greater than 1.0."
                )

            db.execute(
                """
                INSERT INTO bet_legs (
                    slip_id,
                    event_id,
                    away_team,
                    home_team,
                    market,
                    selection,
                    line,
                    decimal_odds,
                    model_probability,
                    created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slip_id,
                    leg.get("event_id"),
                    str(leg["away"]),
                    str(leg["home"]),
                    leg.get(
                        "market",
                        "Full-game total",
                    ),
                    selection,
                    leg.get("line"),
                    odds,
                    leg.get("model_probability"),
                    created,
                ),
            )

        saved_count = db.execute(
            """
            SELECT COUNT(*)
            FROM bet_legs
            WHERE slip_id=?
            """,
            (slip_id,),
        ).fetchone()[0]

        if saved_count != len(legs):
            raise RuntimeError(
                "Betslip verification failed."
            )

    return slip_id


def load_slips():

    with connect_db() as db:

        return pd.read_sql_query(
            """
            SELECT
                s.slip_id,
                s.label,
                s.bookmaker,
                s.created_at_utc,
                s.stake,
                s.status,
                COUNT(l.leg_id) AS legs,
                GROUP_CONCAT(
                    l.away_team || ' @ ' ||
                    l.home_team || ': ' ||
                    l.selection || ' ' ||
                    COALESCE(CAST(l.line AS TEXT), ''),
                    ' | '
                ) AS selections
            FROM bet_slips s
            LEFT JOIN bet_legs l
                ON l.slip_id=s.slip_id
            GROUP BY s.slip_id
            ORDER BY s.created_at_utc DESC
            """,
            db,
        )


def load_legs(slip_id):

    with connect_db() as db:

        return pd.read_sql_query(
            """
            SELECT *
            FROM bet_legs
            WHERE slip_id=?
            ORDER BY leg_id
            """,
            db,
            params=(slip_id,),
        )


def refresh_slip_status(slip_id):

    with connect_db() as db:

        results = [
            row[0]
            for row in db.execute(
                """
                SELECT result
                FROM bet_legs
                WHERE slip_id=?
                """,
                (slip_id,),
            ).fetchall()
        ]

        status = (
            "Pending"
            if not results or "Pending" in results
            else "Lost"
            if "Lost" in results
            else "Won"
            if all(
                result in {"Won", "Void"}
                for result in results
            )
            else "Settled"
        )

        db.execute(
            """
            UPDATE bet_slips
            SET status=?
            WHERE slip_id=?
            """,
            (status, slip_id),
        )


# ============================================================
# APPLICATION DATA LOADING
# ============================================================

with st.spinner("Checking NBA schedule..."):

    schedule_count, schedule_status, schedule_updated = (
        sync_schedule()
    )

games, scoreboard_status, scoreboard_updated = (
    fetch_scoreboard()
)

odds, odds_status, odds_updated = (
    fetch_betway_totals()
)

with st.spinner(
    "Loading historical NBA results..."
):

    history_count, history_status, history_updated = (
        sync_historical_games()
    )

with connect_db() as db:

    history_signature = db.execute(
        """
        SELECT
            COUNT(*),
            MAX(source_updated_utc)
        FROM historical_games
        """
    ).fetchone()


# Correctly defined at module level.
# This fixes the misplaced indentation in the previous version.
model_bundle, team_history, model_info = (
    cached_ridge_training(
        history_signature[0],
        history_signature[1],
    )
)

today = now_sast_dt().date()
max_day = today + timedelta(days=30)

schedule_for_model = load_schedule(
    today,
    max_day,
)

game_predictions = (
    build_game_predictions(
        schedule_for_model,
        model_bundle,
        team_history,
    )
    if model_bundle
    else {}
)

modelled_odds = (
    add_model_probabilities(
        odds,
        game_predictions,
        model_info,
    )
    if model_info
    else odds
)

algorithm_picks = build_algorithm_picks(
    schedule_for_model,
    odds,
    game_predictions,
)

algorithm_pick_count = sum(
    1
    for pick in algorithm_picks.values()
    if pick["status"] == "PICK"
)

audit_count = count_algorithm_audits()


# ============================================================
# MAIN INTERFACE
# ============================================================

st.title("🏀 COURTSIDE AI")

st.caption(
    "NBA intelligence • Fixtures • Live games • "
    "Betway totals analysis"
)

st.markdown(
    f"### {now_sast()}"
)


with st.sidebar:

    st.subheader("COURTSIDE AI")

    section = st.radio(
        "Navigation",
        [
            "NBA Calendar",
            "Created Betslips",
            "Live Dashboard",
            "Betway Over/Under",
            "Market Decision",
            "Model & Data Status",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("NBA DATA SOURCE")

    st.write("SportAPI.ai")
    st.write(schedule_status)

    st.caption(
        f"Saved upcoming games: {schedule_count}"
    )

    st.caption(
        f"Last successful sync: "
        f"{schedule_updated or 'Not synced'}"
    )

    if st.button(
        "Refresh NBA schedule now",
        use_container_width=True,
    ):

        with st.spinner(
            "Retrieving NBA fixtures..."
        ):

            count, message, stamp = sync_schedule(
                force=True
            )

        if "Successfully" in message:
            st.success(message)
        else:
            st.warning(message)

        st.rerun()

    st.divider()

    st.caption(
        f"Live data: {scoreboard_status}"
    )

    st.caption(
        f"Odds: {odds_status}"
    )

    st.caption(
        "Historical model: "
        + model_info.get(
            "status",
            "Unavailable",
        )
    )


# ============================================================
# NBA CALENDAR
# ============================================================

if section == "NBA Calendar":

    st.header(
        "NBA Calendar — Next 30 Days"
    )

    selected_day = st.date_input(
        "Choose a date",
        value=today,
        min_value=today,
        max_value=max_day,
    )

    day_games = load_schedule(
        selected_day,
        selected_day,
    )

    if day_games.empty:

        st.info(
            "No saved fixtures for this date."
        )

    else:

        for _, game in day_games.iterrows():

            tip = "Time TBD"

            if (
                pd.notna(game.tipoff_utc)
                and game.tipoff_utc
            ):

                try:
                    tip = datetime.fromisoformat(
                        game.tipoff_utc
                    ).astimezone(
                        SAST
                    ).strftime(
                        "%H:%M SAST"
                    )

                except ValueError:
                    pass

            with st.container(border=True):

                c1, c2, c3 = st.columns(
                    [3, 1, 3]
                )

                c1.markdown(
                    f"**{game.away_team}**"
                )

                c2.markdown(
                    f"**{tip}**"
                )

                c3.markdown(
                    f"**{game.home_team}**"
                )

                st.caption(
                    f"{game.status} • "
                    f"Game ID: {game.event_id}"
                )

                key = (
                    team_key(game.away_team),
                    team_key(game.home_team),
                )

                projection = game_predictions.get(key)

                if projection is not None:

                    st.metric(
                        "Ridge projected total points (RTP)",
                        f"{projection:.1f}",
                    )

                pick = algorithm_picks.get(key)

                if pick:

                    if pick["status"] == "PICK":

                        st.success(
                            f"COURTSIDE AI PICK: "
                            f"{pick['selection']} "
                            f"{pick['line']}"
                        )

                        st.caption(
                            f"Selection rule: {pick['rule']}"
                        )

                    elif pick["status"] == "BETWAY_UNAVAILABLE":

                        st.warning(
                            "No available Betway totals market "
                            "for this fixture."
                        )

                    elif pick["status"] == "RTP_UNAVAILABLE":

                        st.warning(
                            "RTP unavailable. No selection generated."
                        )

                    else:

                        st.info(
                            "No eligible selection under the "
                            "agreed algorithm rules."
                        )

                else:

                    st.info(
                        "No algorithm result is available "
                        "for this fixture."
                    )

                game_markets = [
                    row
                    for row in odds
                    if (
                        team_key(row.get("away", "")) == key[0]
                        and team_key(row.get("home", "")) == key[1]
                    )
                ]

                if game_markets:

                    st.caption(
                        "Available Betway totals:"
                    )

                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Selection": row["selection"],
                                    "Line": row["line"],
                                    "Betway odds": row["decimal_odds"],
                                }
                                for row in game_markets
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                elif projection is None:

                    st.caption(
                        "Model projection unavailable: "
                        "not enough recent history for "
                        "one or both teams."
                    )

    st.divider()

    st.subheader(
        "All Upcoming Fixtures"
    )

    all_games = load_schedule(
        today,
        max_day,
    )

    if not all_games.empty:

        view = all_games[
            [
                "game_date_sast",
                "tipoff_utc",
                "away_team",
                "home_team",
                "status",
            ]
        ].copy()

        view["tipoff_sast"] = (
            pd.to_datetime(
                view["tipoff_utc"],
                utc=True,
                errors="coerce",
            )
            .dt.tz_convert(SAST)
            .dt.strftime("%H:%M SAST")
        )

        st.dataframe(
            view[
                [
                    "game_date_sast",
                    "tipoff_sast",
                    "away_team",
                    "home_team",
                    "status",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.warning(
            "No upcoming games are saved yet."
        )


# ============================================================
# CREATED BETSLIPS
# ============================================================

elif section == "Created Betslips":

    st.header("Created Betslips")

    slips = load_slips()

    if slips.empty:

        st.info(
            "No saved betslips yet."
        )

    else:

        st.dataframe(
            slips.drop(
                columns=["slip_id"]
            ),
            use_container_width=True,
            hide_index=True,
        )

        slip_id = st.selectbox(
            "Open betslip",
            slips.slip_id.tolist(),
            format_func=lambda value: (
                f"{slips.loc[slips.slip_id == value, 'label'].iloc[0]}"
                f" • {value[:8]}"
            ),
        )

        legs = load_legs(slip_id)

        if not legs.empty:

            st.subheader("Betslip selections")

            st.dataframe(
                legs[
                    [
                        "away_team",
                        "home_team",
                        "market",
                        "selection",
                        "line",
                        "decimal_odds",
                        "result",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader(
                "Settle a Selection"
            )

            for _, leg in legs.iterrows():

                with st.expander(
                    f"{leg.away_team} @ {leg.home_team}"
                ):

                    outcomes = [
                        "Pending",
                        "Won",
                        "Lost",
                        "Void",
                    ]

                    current = (
                        leg.result
                        if leg.result in outcomes
                        else "Pending"
                    )

                    result = st.selectbox(
                        "Outcome",
                        outcomes,
                        index=outcomes.index(current),
                        key=f"result_{leg.leg_id}",
                    )

                    c1, c2 = st.columns(2)

                    away_score = c1.number_input(
                        "Final away score",
                        min_value=0,
                        value=0,
                        key=f"away_{leg.leg_id}",
                    )

                    home_score = c2.number_input(
                        "Final home score",
                        min_value=0,
                        value=0,
                        key=f"home_{leg.leg_id}",
                    )

                    if st.button(
                        "Save result",
                        key=f"settle_{leg.leg_id}",
                    ):

                        with connect_db() as db:

                            db.execute(
                                """
                                UPDATE bet_legs
                                SET
                                    result=?,
                                    final_away_score=?,
                                    final_home_score=?
                                WHERE leg_id=?
                                """,
                                (
                                    result,
                                    away_score,
                                    home_score,
                                    int(leg.leg_id),
                                ),
                            )

                        refresh_slip_status(slip_id)

                        st.success(
                            "Result saved."
                        )

                        st.rerun()

    with st.expander(
        "Manually Add Betslip"
    ):

        with st.form(
            "manual_betslip"
        ):

            label = st.text_input(
                "Betslip name"
            )

            bookmaker = st.text_input(
                "Bookmaker",
                "Betway",
            )

            stake = st.number_input(
                "Stake (ZAR)",
                min_value=0.0,
                value=0.0,
            )

            away = st.text_input(
                "Away team"
            )

            home = st.text_input(
                "Home team"
            )

            selection = st.selectbox(
                "Selection",
                ["Over", "Under"],
            )

            line = st.number_input(
                "Total-points line",
                value=220.5,
                step=0.5,
            )

            price = st.number_input(
                "Decimal odds",
                min_value=1.01,
                value=1.90,
                step=0.01,
            )

            submitted = st.form_submit_button(
                "Save betslip"
            )

            if submitted:

                if (
                    not label.strip()
                    or not away.strip()
                    or not home.strip()
                ):

                    st.error(
                        "Enter the slip name and both teams."
                    )

                else:

                    try:

                        new_id = save_slip(
                            label,
                            bookmaker,
                            stake or None,
                            [
                                {
                                    "away": away,
                                    "home": home,
                                    "selection": selection,
                                    "line": line,
                                    "decimal_odds": price,
                                }
                            ],
                            "Manually entered",
                        )

                        st.success(
                            f"Betslip saved successfully. "
                            f"Reference: {new_id[:8]}"
                        )

                        st.rerun()

                    except (
                        ValueError,
                        sqlite3.Error,
                        RuntimeError,
                    ) as error:

                        st.error(
                            f"Could not save betslip: {error}"
                        )


# ============================================================
# LIVE DASHBOARD
# ============================================================

elif section == "Live Dashboard":

    st.header(
        "Live NBA Dashboard"
    )

    st.caption(
        "Live data is refreshed from SportAPI.ai."
    )

    if games:

        st.success(
            f"{len(games)} NBA game(s) currently live."
        )

        st.dataframe(
            pd.DataFrame(games),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "There are currently no live NBA games, "
            "or the live feed is temporarily unavailable."
        )

    st.caption(
        scoreboard_status
    )

    st.subheader(
        "Today's Saved Fixtures"
    )

    today_games = load_schedule(
        today,
        today,
    )

    if not today_games.empty:

        st.dataframe(
            today_games[
                [
                    "away_team",
                    "home_team",
                    "status",
                    "tipoff_utc",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No fixtures saved for today."
        )


# ============================================================
# BETWAY OVER/UNDER MARKETS
# ============================================================

elif section == "Betway Over/Under":

    st.header(
        "Betway Over/Under Markets"
    )

    if odds:

        display_odds = pd.DataFrame(
            [
                {
                    "Away": row["away"],
                    "Home": row["home"],
                    "Selection": row["selection"],
                    "Line": row["line"],
                    "Betway odds": row["decimal_odds"],
                    "RTP": (
                        round(
                            row["projected_total"],
                            1,
                        )
                        if row.get("projected_total") is not None
                        else None
                    ),
                }
                for row in modelled_odds
            ]
        )

        st.dataframe(
            display_odds,
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Betway prices shown are from the UK bookmaker "
            "feed supplied by The Odds API. Confirm the "
            "market and price in your own Betway account "
            "before betting."
        )

        available_indices = [
            index
            for index, row in enumerate(modelled_odds)
            if (
                algorithm_picks.get(
                    (
                        team_key(row["away"]),
                        team_key(row["home"]),
                    ),
                    {},
                ).get("status") == "PICK"
            )
        ]

        recommended_indices = []

        for index in available_indices:

            row = modelled_odds[index]

            pick = algorithm_picks.get(
                (
                    team_key(row["away"]),
                    team_key(row["home"]),
                )
            )

            if (
                pick
                and row["selection"] == pick["selection"]
                and float(row["line"]) == float(pick["line"])
            ):

                recommended_indices.append(index)

        if recommended_indices:

            selected = st.multiselect(
                "Select recommended outcomes to save",
                recommended_indices,
                format_func=lambda index: (
                    f"{modelled_odds[index]['away']} @ "
                    f"{modelled_odds[index]['home']} — "
                    f"{modelled_odds[index]['selection']} "
                    f"{modelled_odds[index]['line']} @ "
                    f"{modelled_odds[index]['decimal_odds']:.2f}"
                ),
            )

            with st.form(
                "save_provider_slip"
            ):

                label = st.text_input(
                    "Betslip name",
                    "NBA totals",
                )

                stake = st.number_input(
                    "Stake (optional, ZAR)",
                    min_value=0.0,
                    value=0.0,
                )

                notes = st.text_input(
                    "Notes"
                )

                submitted = st.form_submit_button(
                    "Save selected markets"
                )

                if submitted:

                    if not selected:

                        st.error(
                            "Select at least one recommended market."
                        )

                    else:

                        try:

                            new_id = save_slip(
                                label,
                                "Betway",
                                stake or None,
                                [
                                    {
                                        **modelled_odds[index],
                                        "market": "Full-game total",
                                    }
                                    for index in selected
                                ],
                                notes,
                            )

                            st.success(
                                f"Betslip saved successfully. "
                                f"Reference: {new_id[:8]}"
                            )

                            st.rerun()

                        except (
                            ValueError,
                            sqlite3.Error,
                            RuntimeError,
                        ) as error:

                            st.error(
                                f"Could not save betslip: {error}"
                            )

        else:

            st.warning(
                "No eligible algorithm recommendations "
                "are currently available to save."
            )

    else:

        st.warning(
            odds_status
        )

    st.caption(
        f"Model status: "
        f"{model_info.get('status', 'Not trained')}"
    )


# ============================================================
# MARKET DECISION
# ============================================================

elif section == "Market Decision":

    st.header(
        "COURTSIDE AI — Market Decisions"
    )

    st.caption(
        "Selections are generated using your agreed RTP "
        "and available Betway totals rules. They are "
        "deterministic recommendations, not guaranteed outcomes."
    )

    if algorithm_picks:

        decision_rows = []

        for pick in algorithm_picks.values():

            decision_rows.append(
                {
                    "Match": (
                        f"{pick['away']} @ {pick['home']}"
                    ),
                    "RTP": (
                        round(pick["rtp"], 1)
                        if pick["rtp"] is not None
                        else "Unavailable"
                    ),
                    "Selection": (
                        f"{pick['selection']} {pick['line']}"
                        if pick["status"] == "PICK"
                        else "No selection"
                    ),
                    "Rule": (
                        pick["rule"]
                        or "None"
                    ),
                    "Status": pick["status"],
                }
            )

        st.dataframe(
            pd.DataFrame(decision_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.metric(
            "Eligible recommendations",
            algorithm_pick_count,
        )

    else:

        st.info(
            "No upcoming fixtures are available "
            "for algorithm analysis."
        )

    st.divider()

    st.subheader(
        "Model information"
    )

    st.write(
        f"Model status: {model_info.get('status', 'Unavailable')}"
    )

    if model_info.get("rmse") is not None:

        st.write(
            f"Chronological validation RMSE: "
            f"{model_info['rmse']:.2f} points"
        )

        st.write(
            f"Validation games: "
            f"{model_info['validation_games']}"
        )

    st.caption(
        "The selection algorithm has not been established "
        "as profitable. Historical backtesting is required "
        "before drawing conclusions about its performance."
    )


# ============================================================
# MODEL AND DATA STATUS
# ============================================================

else:

    st.header(
        "Model & Data Status"
    )

    st.subheader(
        "Data Provider"
    )

    st.write(
        f"Schedule: {schedule_status}"
    )

    st.write(
        f"Live feed: {scoreboard_status}"
    )

    st.write(
        f"Odds feed: {odds_status}"
    )

    st.write(
        f"Saved upcoming games: {schedule_count}"
    )

    st.write(
        "Schedule refresh interval: Six hours, "
        "with manual refresh available."
    )

    st.write(
        "Timezone: Africa/Johannesburg (SAST, UTC+2)."
    )

    st.divider()

    st.subheader(
        "Historical Ridge Engine"
    )

    st.write(
        f"Historical data: {history_status}"
    )

    st.write(
        f"Historical games stored: {history_count}"
    )

    st.write(
        f"Model: {model_info.get('status', 'Unavailable')}"
    )

    st.write(
        f"Training examples: "
        f"{model_info.get('training_rows', 0)}"
    )

    if model_info.get("rmse") is not None:

        st.write(
            f"Chronological validation RMSE: "
            f"{model_info['rmse']:.2f} points"
        )

        st.write(
            f"Games used for validation: "
            f"{model_info['validation_games']}"
        )

    st.write(
        f"Fixtures with model projections: "
        f"{len(game_predictions)}"
    )

    st.write(
        f"Betway total selections: {len(odds)}"
    )

    st.write(
        f"Eligible algorithm recommendations: "
        f"{algorithm_pick_count}"
    )

    st.write(
        f"Unique algorithm audit records: "
        f"{audit_count}"
    )

    if not model_bundle:

        st.warning(
            "The Ridge engine is not ready yet. "
            "Check the historical-data status. "
            "No selections will be generated without "
            "a valid RTP."
        )

    else:

        st.success(
            "Ridge engine trained from historical NBA "
            "game results. Predictions are estimates, "
            "not guarantees."
        )

    st.divider()

    if st.button(
        "Refresh historical NBA data now"
    ):

        with st.spinner(
            "Refreshing historical team game data..."
        ):

            count, message, stamp = (
                sync_historical_games(
                    force=True
                )
            )

        if count >= 150:
            st.success(message)
        else:
            st.warning(message)

        # The history changed, so invalidate the cached model.
        cached_ridge_training.clear()

        st.rerun()
