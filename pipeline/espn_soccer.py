"""Premier League player match stats (shots, shots on target, fouls, cards, assists)
from ESPN's public feed. Finished games are cached, so each run only fetches new ones.

Writes data/espn_soccer/games/<event id>.json in a compact shape:
  {"id", "date", "home", "away", "players": [{"name", "team", "starter", "pos", "sub_in", "sub_out",
                                              "g", "a", "sh", "sot", "fc", "fs", "yc", "rc", "off"}]}
"""
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"
ROOT = Path(__file__).resolve().parent.parent / "data" / "espn_soccer"
SEASON_START = datetime(2026, 8, 14, tzinfo=timezone.utc)
UA = {"User-Agent": "Mozilla/5.0 (pl-stats personal app)"}

STAT_NAMES = {"totalGoals": "g", "goalAssists": "a", "totalShots": "sh", "shotsOnTarget": "sot",
              "foulsCommitted": "fc", "foulsSuffered": "fs", "yellowCards": "yc", "redCards": "rc",
              "offsides": "off", "saves": "sv"}


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + attempt)
    return None


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def compact(ev_id, s):
    comp = ((s.get("header") or {}).get("competitions") or [{}])[0]
    cs = comp.get("competitors") or []
    side = {c.get("homeAway"): (c.get("team") or {}).get("displayName", "") for c in cs}
    out = {"id": ev_id, "date": comp.get("date"), "home": side.get("home", ""), "away": side.get("away", ""),
           "formation": {}, "players": []}
    for team in s.get("rosters") or []:
        tname = (team.get("team") or {}).get("displayName", "")
        if team.get("formation"):
            out["formation"][tname] = team["formation"]
        for p in team.get("roster") or []:
            st = {}
            for x in p.get("stats") or []:
                k = STAT_NAMES.get(x.get("name"))
                if k:
                    st[k] = num(x.get("value", x.get("displayValue")))
            rec = {"name": (p.get("athlete") or {}).get("displayName", ""), "team": tname,
                   "starter": bool(p.get("starter")), "pos": (p.get("position") or {}).get("abbreviation", ""),
                   "sub_in": bool(p.get("subbedIn")), "sub_out": bool(p.get("subbedOut"))}
            rec.update({k: int(v) for k, v in st.items()})
            if rec["starter"] or rec["sub_in"] or any(st.values()):
                out["players"].append(rec)
    return out


def main(days_back=None):
    (ROOT / "games").mkdir(parents=True, exist_ok=True)
    (ROOT / "days").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    day = SEASON_START if days_back is None else now - timedelta(days=days_back)
    fetched = new_games = 0
    while day <= now + timedelta(days=1):
        key = day.strftime("%Y%m%d")
        path = ROOT / "days" / f"{key}.json"
        recent = day >= now - timedelta(days=3)
        if path.exists() and not recent:
            events = json.loads(path.read_text())
        else:
            sb = get(f"{BASE}/scoreboard?dates={key}")
            fetched += 1
            if sb is None:
                day += timedelta(days=1)
                continue
            events = []
            for ev in sb.get("events") or []:
                st = ((ev.get("status") or {}).get("type") or {})
                events.append({"id": ev.get("id"), "done": bool(st.get("completed")), "date": ev.get("date")})
            path.write_text(json.dumps(events))
        for ev in events:
            gpath = ROOT / "games" / f"{ev['id']}.json"
            if ev["done"] and not gpath.exists():
                s = get(f"{BASE}/summary?event={ev['id']}")
                if s:
                    gpath.write_text(json.dumps(compact(ev["id"], s), separators=(",", ":")))
                    new_games += 1
        day += timedelta(days=1)
    total = len(list((ROOT / "games").glob("*.json")))
    print(f"ESPN soccer: {fetched} days checked, {new_games} new games, {total} games cached")


def load_games():
    if not (ROOT / "games").exists():
        return []
    return [json.loads(p.read_text()) for p in sorted((ROOT / "games").glob("*.json"))]


if __name__ == "__main__":
    main()
