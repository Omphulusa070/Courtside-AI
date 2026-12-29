"""COURTSIDE AI reusable backend functions and safe SQLite migrations."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def market_assessment(
    model_probability: Optional[float],
    decimal_odds: float,
    min_probability_edge: float = 0.03,
    min_expected_roi: float = 0.02,
) -> dict:
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be greater than 1.0")

    if (
        model_probability is None
        or not 0.0 < model_probability < 1.0
    ):
        return {
            "recommendation": "NO BET",
            "reason": "No validated model probability available",
            "implied_probability": 1.0 / decimal_odds,
            "probability_edge": None,
            "expected_roi": None,
        }

    implied = 1.0 / decimal_odds
    edge = model_probability - implied
    roi = model_probability * decimal_odds - 1.0

    qualifies = (
        edge >= min_probability_edge
        and roi >= min_expected_roi
    )

    return {
        "recommendation": (
            "VALUE CANDIDATE" if qualifies else "NO BET"
        ),
        "reason": (
            "Both edge and expected-return thresholds passed"
            if qualifies
            else "Value thresholds not met"
        ),
        "implied_probability": implied,
        "probability_edge": edge,
        "expected_roi": roi,
    }


def initialize_database(path: str | Path) -> None:
    """
    Create missing tables without deleting existing records.

    Existing fixtures, historical games, betslips and betslip
    selections are preserved.
    """

    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")

        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS bet_slips (
                slip_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                bookmaker TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                stake REAL,
                status TEXT NOT NULL DEFAULT 'Pending',
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS bet_legs (
                leg_id INTEGER PRIMARY KEY AUTOINCREMENT,
                slip_id TEXT NOT NULL,
                event_id TEXT,
                away_team TEXT NOT NULL,
                home_team TEXT NOT NULL,
                market TEXT NOT NULL,
                selection TEXT NOT NULL,
                line REAL,
                decimal_odds REAL NOT NULL CHECK(decimal_odds > 1),
                model_probability REAL,
                result TEXT NOT NULL DEFAULT 'Pending',
                final_away_score INTEGER,
                final_home_score INTEGER,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY(slip_id)
                    REFERENCES bet_slips(slip_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_bet_slips_status
            ON bet_slips(status);

            CREATE INDEX IF NOT EXISTS idx_bet_legs_slip
            ON bet_legs(slip_id);

            CREATE TABLE IF NOT EXISTS schedule_games (
                event_id TEXT PRIMARY KEY,
                game_date_sast TEXT NOT NULL,
                tipoff_utc TEXT,
                away_team TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_code TEXT,
                home_code TEXT,
                status TEXT,
                raw_status INTEGER,
                away_score INTEGER,
                home_score INTEGER,
                season TEXT,
                source_updated_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_schedule_date
            ON schedule_games(game_date_sast);

            CREATE TABLE IF NOT EXISTS data_sync (
                data_key TEXT PRIMARY KEY,
                last_success_utc TEXT NOT NULL,
                source TEXT,
                record_count INTEGER
            );

            CREATE TABLE IF NOT EXISTS historical_games (
                event_id TEXT PRIMARY KEY,
                start_utc TEXT NOT NULL,
                season TEXT,
                stage TEXT,
                home_id INTEGER NOT NULL,
                away_id INTEGER NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_score REAL NOT NULL,
                away_score REAL NOT NULL,
                source_updated_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_historical_start
            ON historical_games(start_utc);

            CREATE TABLE IF NOT EXISTS generated_slips (
                fingerprint TEXT PRIMARY KEY,
                slip_id TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS algorithm_selections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL UNIQUE,
                event_id TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_team TEXT NOT NULL,
                rtp REAL,
                available_lines TEXT,
                selection TEXT,
                selected_line REAL,
                applied_rule TEXT,
                status TEXT NOT NULL,
                algorithm_version TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_algorithm_event
            ON algorithm_selections(event_id);

            CREATE INDEX IF NOT EXISTS idx_algorithm_created
            ON algorithm_selections(created_at_utc);
            """
        )

        required = {
            "bet_slips",
            "bet_legs",
            "schedule_games",
            "data_sync",
            "historical_games",
            "generated_slips",
            "algorithm_selections",
        }

        actual = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        missing = sorted(required - actual)

        if missing:
            raise RuntimeError(
                "Database initialisation failed. Missing tables: "
                + ", ".join(missing)
            )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
