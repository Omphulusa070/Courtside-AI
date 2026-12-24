"""COURTSIDE AI — 30-day NBA calendar, persistent schedule cache and betslip history.

SAST display timezone. UI reruns every second; NBA schedule is refreshed at most
once every six hours (or manually), and persisted in SQLite between app runs.
Live scoreboard and odds requests retain their own short cache windows.
"""
from __future__ import annotations
import os, sqlite3, uuid
from datetime import datetime, timezone, timedelta, date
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
NBA_SCOREBOARD_URL = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
NBA_SCHEDULE_URL = os.getenv("NBA_SCHEDULE_URL", "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json")
REQUEST_TIMEOUT = 12
SCHEDULE_REFRESH_HOURS = 6

st.set_page_config(page_title="COURTSIDE AI", page_icon="🏀", layout="wide")
initialize_database(DB_PATH)
st_autorefresh(interval=1_000, key="courtside_live_refresh")

def secret_value(name: str) -> str:
    """Read a deployment secret first, with environment-variable fallback."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "")).strip()

def now_sast_dt() -> datetime: return datetime.now(SAST)
def now_sast() -> str: return now_sast_dt().strftime("%A, %d %B %Y • %H:%M:%S SAST")
def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def _team_name(team: dict[str, Any]) -> str:
    return " ".join(str(x) for x in (team.get("teamCity"), team.get("teamName")) if x) or str(team.get("teamTricode") or "Unknown")

def _parse_schedule_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    league = payload.get("leagueSchedule") or payload
    dates = league.get("gameDates") or []
    games: list[dict[str, Any]] = []
    for day in dates:
        for g in day.get("games", []) or []:
            away, home = g.get("awayTeam") or {}, g.get("homeTeam") or {}
            event_id = str(g.get("gameId") or "")
            if not event_id: continue
            utc_raw = g.get("gameDateTimeUTC") or g.get("gameTimeUTC")
            try:
                tip_dt = datetime.fromisoformat(str(utc_raw).replace("Z", "+00:00")) if utc_raw else None
                if tip_dt and tip_dt.tzinfo is None: tip_dt = tip_dt.replace(tzinfo=timezone.utc)
                day_sast = tip_dt.astimezone(SAST).date().isoformat() if tip_dt else str(g.get("gameDate") or day.get("gameDate") or "")[:10]
            except (ValueError, TypeError):
                tip_dt, day_sast = None, str(g.get("gameDate") or day.get("gameDate") or "")[:10]
            if not day_sast: continue
            games.append({
                "event_id": event_id, "game_date_sast": day_sast,
                "tipoff_utc": tip_dt.astimezone(timezone.utc).isoformat() if tip_dt else None,
                "away_team": _team_name(away), "home_team": _team_name(home),
                "away_code": away.get("teamTricode"), "home_code": home.get("teamTricode"),
                "status": g.get("gameStatusText") or "Scheduled", "raw_status": g.get("gameStatus"),
                "away_score": away.get("score"), "home_score": home.get("score"),
                "season": str(g.get("seasonYear") or league.get("seasonYear") or "")
            })
    return games

def _schedule_stale() -> bool:
    with connect_db() as db:
        row = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        count = db.execute("SELECT COUNT(*) FROM schedule_games").fetchone()[0]
    if not row or count == 0: return True
    try:
        last = datetime.fromisoformat(row[0])
        if last.tzinfo is None: last = last.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - last >= timedelta(hours=SCHEDULE_REFRESH_HOURS)
    except ValueError: return True

def sync_schedule(force: bool = False) -> tuple[int, str, str]:
    """Refresh upcoming 30-day schedule only when stale; preserve cached data on errors."""
    if not force and not _schedule_stale():
        with connect_db() as db:
            n = db.execute("SELECT COUNT(*) FROM schedule_games WHERE game_date_sast BETWEEN ? AND ?",
                           (now_sast_dt().date().isoformat(), (now_sast_dt().date()+timedelta(days=30)).isoformat())).fetchone()[0]
            stamp = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        return n, "Using saved SQLite schedule", stamp[0] if stamp else ""
    try:
        response = requests.get(NBA_SCHEDULE_URL, timeout=REQUEST_TIMEOUT, headers={"User-Agent":"Mozilla/5.0"})
        response.raise_for_status()
        parsed = _parse_schedule_payload(response.json())
        today = now_sast_dt().date(); end = today + timedelta(days=30)
        parsed = [g for g in parsed if today.isoformat() <= g["game_date_sast"] <= end.isoformat()]
        if not parsed:
            raise ValueError("Schedule source returned no games in the next 30 days; saved data was kept.")
        stamp = utc_now()
        with connect_db() as db:
            db.executemany("""INSERT INTO schedule_games
                (event_id,game_date_sast,tipoff_utc,away_team,home_team,away_code,home_code,status,raw_status,away_score,home_score,season,source_updated_utc)
                VALUES(:event_id,:game_date_sast,:tipoff_utc,:away_team,:home_team,:away_code,:home_code,:status,:raw_status,:away_score,:home_score,:season,:source_updated_utc)
                ON CONFLICT(event_id) DO UPDATE SET game_date_sast=excluded.game_date_sast,tipoff_utc=excluded.tipoff_utc,
                away_team=excluded.away_team,home_team=excluded.home_team,away_code=excluded.away_code,home_code=excluded.home_code,
                status=excluded.status,raw_status=excluded.raw_status,away_score=excluded.away_score,home_score=excluded.home_score,
                season=excluded.season,source_updated_utc=excluded.source_updated_utc""",
                [{**g, "source_updated_utc": stamp} for g in parsed])
            db.execute("INSERT INTO data_sync(data_key,last_success_utc,source,record_count) VALUES('nba_schedule',?,?,?) ON CONFLICT(data_key) DO UPDATE SET last_success_utc=excluded.last_success_utc,source=excluded.source,record_count=excluded.record_count",
                       (stamp, NBA_SCHEDULE_URL, len(parsed)))
            # Remove expired games only after a successful schedule refresh.
            db.execute("DELETE FROM schedule_games WHERE game_date_sast < ?", (today.isoformat(),))
        return len(parsed), f"Updated schedule from NBA feed ({len(parsed)} games)", stamp
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        with connect_db() as db:
            n = db.execute("SELECT COUNT(*) FROM schedule_games WHERE game_date_sast BETWEEN ? AND ?",
                           (now_sast_dt().date().isoformat(), (now_sast_dt().date()+timedelta(days=30)).isoformat())).fetchone()[0]
            row = db.execute("SELECT last_success_utc FROM data_sync WHERE data_key='nba_schedule'").fetchone()
        return n, f"Schedule refresh failed; showing saved data. ({exc})", row[0] if row else ""

def load_schedule(start: date, end: date) -> pd.DataFrame:
    with connect_db() as db:
        return pd.read_sql_query("SELECT * FROM schedule_games WHERE game_date_sast BETWEEN ? AND ? ORDER BY game_date_sast,tipoff_utc,away_team",
                                 db, params=(start.isoformat(), end.isoformat()))

@st.cache_data(ttl=15, show_spinner=False)
def fetch_scoreboard() -> tuple[list[dict[str, Any]], str, str]:
    try:
        r=requests.get(NBA_SCOREBOARD_URL,timeout=REQUEST_TIMEOUT); r.raise_for_status()
        games=[]
        for g in r.json().get("scoreboard",{}).get("games",[]):
            a,h=g.get("awayTeam") or {},g.get("homeTeam") or {}; raw=g.get("gameTimeUTC")
            try: tip=datetime.fromisoformat(raw.replace("Z","+00:00")).astimezone(SAST).strftime("%d %b %Y, %H:%M SAST") if raw else "Time TBD"
            except (ValueError,AttributeError): tip="Time TBD"
            games.append({"event_id":str(g.get("gameId") or ""),"away":_team_name(a),"home":_team_name(h),"status":g.get("gameStatusText","Unknown"),"away_score":a.get("score"),"home_score":h.get("score"),"tip_sast":tip})
        return games,"Connected",datetime.now(timezone.utc).isoformat()
    except (requests.RequestException,ValueError,TypeError) as e: return [],f"Unavailable: {e}",datetime.now(timezone.utc).isoformat()

@st.cache_data(ttl=30, show_spinner=False)
def fetch_betway_totals() -> tuple[list[dict[str, Any]], str, str]:
    url=secret_value("ODDS_API_URL"); key=secret_value("ODDS_API_KEY")
    if not url or not key: return [],"Not configured — add ODDS_API_URL and ODDS_API_KEY in app secrets.",""
    try:
        r=requests.get(url,params={"apiKey":key,"bookmakers":"betway","markets":"totals"},timeout=REQUEST_TIMEOUT); r.raise_for_status()
        payload=r.json(); events=payload if isinstance(payload,list) else payload.get("events",[]); rows=[]
        for ev in events:
            for book in ev.get("bookmakers",[]):
                if str(book.get("key",book.get("title",""))).lower().replace(" ","") not in {"betway","betwaymw"}: continue
                for market in book.get("markets",[]):
                    if str(market.get("key",market.get("name",""))).lower() not in {"totals","total","over/under"}: continue
                    for out in market.get("outcomes",[]):
                        sel=str(out.get("name","")).strip().title()
                        if sel not in {"Over","Under"}: continue
                        try: price=float(out.get("price",out.get("odds"))); line=float(out.get("point",out.get("line")))
                        except (TypeError,ValueError): continue
                        if price>1: rows.append({"event_id":str(ev.get("id","")),"away":ev.get("away_team",ev.get("away","")),"home":ev.get("home_team",ev.get("home","")),"commence_time":ev.get("commence_time",""),"bookmaker":book.get("title","Betway"),"line":line,"selection":sel,"decimal_odds":price,"last_update":market.get("last_update",book.get("last_update",""))})
        return rows,f"{len(rows)} Betway total selections retrieved",datetime.now(timezone.utc).isoformat()
    except (requests.RequestException,ValueError,TypeError) as e: return [],f"Odds provider error: {e}",datetime.now(timezone.utc).isoformat()

def save_slip(label: str, bookmaker: str, stake: float|None, legs: list[dict[str,Any]], notes: str="") -> str:
    sid=str(uuid.uuid4()); created=utc_now()
    with connect_db() as db:
        db.execute("INSERT INTO bet_slips(slip_id,label,bookmaker,created_at_utc,stake,notes) VALUES(?,?,?,?,?,?)",(sid,label,bookmaker,created,stake,notes))
        for leg in legs:
            db.execute("INSERT INTO bet_legs(slip_id,event_id,away_team,home_team,market,selection,line,decimal_odds,model_probability,created_at_utc) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (sid,leg.get("event_id"),leg["away"],leg["home"],leg.get("market","Full-game total"),leg["selection"],leg.get("line"),leg["decimal_odds"],leg.get("model_probability"),created))
    return sid

def load_slips() -> pd.DataFrame:
    with connect_db() as db:
        return pd.read_sql_query("""SELECT s.slip_id,s.label,s.bookmaker,s.created_at_utc,s.stake,s.status,COUNT(l.leg_id) AS legs,
        GROUP_CONCAT(l.away_team || ' @ ' || l.home_team || ': ' || l.selection || ' ' || COALESCE(CAST(l.line AS TEXT),''),' | ') AS selections
        FROM bet_slips s LEFT JOIN bet_legs l ON l.slip_id=s.slip_id GROUP BY s.slip_id ORDER BY s.created_at_utc DESC""",db)
def load_legs(sid: str) -> pd.DataFrame:
    with connect_db() as db: return pd.read_sql_query("SELECT * FROM bet_legs WHERE slip_id=? ORDER BY leg_id",db,params=(sid,))
def refresh_slip_status(sid: str) -> None:
    with connect_db() as db:
        results=[r[0] for r in db.execute("SELECT result FROM bet_legs WHERE slip_id=?",(sid,)).fetchall()]
        status="Pending" if not results or "Pending" in results else "Lost" if "Lost" in results else "Won" if all(x in {"Won","Void"} for x in results) else "Settled"
        db.execute("UPDATE bet_slips SET status=? WHERE slip_id=?",(status,sid))

# Load cached schedule on every app run; actual network fetch is throttled by SQLite sync timestamp.
with st.spinner("Checking saved NBA schedule…"):
    schedule_count,schedule_status,schedule_updated=sync_schedule()
games,scoreboard_status,scoreboard_updated=fetch_scoreboard()
odds,odds_status,odds_updated=fetch_betway_totals()
today=now_sast_dt().date(); max_day=today+timedelta(days=30)

st.title("🏀 COURTSIDE AI")
st.caption("NBA fixtures • 30-day calendar • saved betslips • SAST")
st.markdown(f"### {now_sast()}")
with st.sidebar:
    st.subheader("COURTSIDE AI")
    section=st.radio("Navigation",["NBA Calendar","Created Betslips","Live Dashboard","Betway Over/Under","Market Decision","Model & Data Status"],label_visibility="collapsed")
    st.divider()
    st.caption("**NBA schedule cache**")
    st.write(schedule_status)
    st.caption(f"Last successful schedule sync: {schedule_updated or 'Not yet synced'}")
    st.caption(f"Saved games in next 30 days: {schedule_count}")
    if st.button("Refresh NBA schedule now",use_container_width=True):
        with st.spinner("Refreshing NBA schedule…"):
            n,msg,stamp=sync_schedule(force=True)
        st.success(msg) if "Updated" in msg else st.warning(msg)
        st.rerun()
    st.divider()
    st.caption(f"Live scoreboard: {scoreboard_status}")
    st.caption(f"Odds feed: {odds_status}")

if section=="NBA Calendar":
    st.header("NBA Calendar — next 30 days")
    selected_day=st.date_input("Choose a date",value=today,min_value=today,max_value=max_day)
    st.caption(f"Showing saved fixtures for {selected_day.strftime('%A, %d %B %Y')} (SAST).")
    day_games=load_schedule(selected_day,selected_day)
    if day_games.empty:
        st.info("No saved NBA fixtures for this date. Use Refresh NBA schedule now in the sidebar to check the source again.")
    else:
        for _,g in day_games.iterrows():
            tip="Time TBC"
            if pd.notna(g.tipoff_utc) and g.tipoff_utc:
                try: tip=datetime.fromisoformat(g.tipoff_utc).astimezone(SAST).strftime("%H:%M SAST")
                except ValueError: pass
            with st.container(border=True):
                c1,c2,c3=st.columns([3,1,3])
                c1.markdown(f"**{g.away_team}**")
                c2.markdown(f"**{tip}**",help="Tip-off converted to South African time")
                c3.markdown(f"**{g.home_team}**")
                st.caption(f"{g.status} • Game ID: {g.event_id}")
    st.divider()
    st.subheader("All saved fixtures in the next 30 days")
    all_games=load_schedule(today,max_day)
    if not all_games.empty:
        view=all_games[["game_date_sast","tipoff_utc","away_team","home_team","status"]].copy()
        view["tipoff_sast"]=pd.to_datetime(view["tipoff_utc"],utc=True,errors="coerce").dt.tz_convert(SAST).dt.strftime("%H:%M SAST")
        st.dataframe(view[["game_date_sast","tipoff_sast","away_team","home_team","status"]],use_container_width=True,hide_index=True)
    else: st.info("The local schedule database is currently empty.")
elif section=="Created Betslips":
    st.header("Created Betslips")
    slips=load_slips()
    if slips.empty: st.info("No betslips saved yet. Add one from the Betway Over/Under page or use the manual entry form below.")
    else:
        st.dataframe(slips.drop(columns=["slip_id"]),use_container_width=True,hide_index=True)
        sid=st.selectbox("Open betslip",slips.slip_id.tolist(),format_func=lambda x:f"{slips.loc[slips.slip_id==x,'label'].iloc[0]} • {x[:8]}")
        legs=load_legs(sid)
        st.dataframe(legs[["away_team","home_team","market","selection","line","decimal_odds","result"]],use_container_width=True,hide_index=True)
        st.markdown("#### Settle a selection")
        for _,leg in legs.iterrows():
            with st.expander(f"{leg.away_team} @ {leg.home_team} — {leg.selection} {leg.line}"):
                result=st.selectbox("Outcome",["Pending","Won","Lost","Void"],index=["Pending","Won","Lost","Void"].index(leg.result),key=f"result_{leg.leg_id}")
                c1,c2=st.columns(2); away_score=c1.number_input("Final away score",min_value=0,value=int(leg.final_away_score or 0),key=f"away_{leg.leg_id}"); home_score=c2.number_input("Final home score",min_value=0,value=int(leg.final_home_score or 0),key=f"home_{leg.leg_id}")
                if st.button("Save result",key=f"settle_{leg.leg_id}"):
                    with connect_db() as db: db.execute("UPDATE bet_legs SET result=?,final_away_score=?,final_home_score=? WHERE leg_id=?",(result,away_score,home_score,int(leg.leg_id)))
                    refresh_slip_status(sid); st.success("Result saved."); st.rerun()
    with st.expander("Manually add a betslip"):
        with st.form("manual_betslip"):
            label=st.text_input("Betslip name"); bookmaker=st.text_input("Bookmaker","Betway"); stake=st.number_input("Stake (ZAR)",min_value=0.0,value=0.0,step=10.0)
            away=st.text_input("Away team"); home=st.text_input("Home team"); selection=st.selectbox("Selection",["Over","Under"]); line=st.number_input("Total-points line",value=220.5,step=0.5); price=st.number_input("Decimal odds",min_value=1.01,value=1.90,step=0.01)
            if st.form_submit_button("Save betslip"):
                if not label.strip() or not away.strip() or not home.strip(): st.error("Enter the slip name and both teams.")
                else: save_slip(label,bookmaker,stake or None,[{"away":away,"home":home,"selection":selection,"line":line,"decimal_odds":price}],"Manually entered"); st.success("Betslip saved.")
elif section=="Live Dashboard":
    st.header("Today's NBA Games")
    st.caption("Live scoreboard cache: 15 seconds. Dashboard refresh: 1 second.")
    if games: st.dataframe(pd.DataFrame(games),use_container_width=True,hide_index=True)
    else: st.warning("No verified live scoreboard data is available right now.")
elif section=="Betway Over/Under":
    st.header("Betway Over/Under Markets")
    if odds:
        st.dataframe(pd.DataFrame(odds),use_container_width=True,hide_index=True)
        st.info("Provider prices can change. Confirm the exact market and price in your Betway account before placing a wager.")
        selected=st.multiselect("Select outcomes to save",list(range(len(odds))),format_func=lambda i:f"{odds[i]['away']} @ {odds[i]['home']} — {odds[i]['selection']} {odds[i]['line']} @ {odds[i]['decimal_odds']:.2f}")
        with st.form("save_provider_slip"):
            label=st.text_input("Betslip name","NBA totals"); stake=st.number_input("Stake (optional, ZAR)",min_value=0.0,value=0.0,step=10.0); notes=st.text_input("Notes (optional)")
            if st.form_submit_button("Save selected markets"):
                if not selected: st.error("Select at least one market.")
                else: save_slip(label,"Betway",stake or None,[{**odds[i],"market":"Full-game total","model_probability":None} for i in selected],notes); st.success("Betslip saved. Find it under Created Betslips.")
    else: st.warning(odds_status)
elif section=="Market Decision":
    st.header("Market Decision")
    st.warning("Automated recommendations remain disabled until the validated historical Ridge prediction engine is connected.")
    st.caption("Demonstration calculator only — enter your own probability; this is not a COURTSIDE AI prediction.")
    probability=st.number_input("Example probability (%)",min_value=0.1,max_value=99.9,value=60.0)/100; price=st.number_input("Decimal odds",min_value=1.01,value=1.90,step=0.01)
    res=market_assessment(probability,price); st.metric("Implied probability",f"{res['implied_probability']:.1%}"); st.metric("Probability edge",f"{res['probability_edge']:+.1%}"); st.metric("Expected ROI",f"{res['expected_roi']:+.1%}"); st.write(res["recommendation"],"—",res["reason"])
else:
    st.header("Model & Data Status")
    st.error("Validated Ridge prediction engine is not yet connected.")
    st.write("This app currently provides a persistent NBA schedule calendar, live scoreboard, configurable odds feed and SQLite betslip history. It does not yet issue model-generated picks.")
    st.write("Schedule cache: SQLite, refreshed every six hours or on manual request. Display timezone: Africa/Johannesburg (SAST, UTC+2).")
