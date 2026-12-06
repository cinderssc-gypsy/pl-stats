"""Football match and player stats from ESPN's public feed, for any league ESPN covers.
Finished games are cached, so each run only fetches new ones.

data/espn_soccer/games/<id>.json (Premier League) or data/espn_soccer/<slug>/games/<id>.json:
  {"id", "date", "home", "away", "hs", "as", "teams": {name: {"c", "k", "f", "s", "st"}}, "formation",
   "players": [{"name", "team", "starter", "pos", "sub_in", "sub_out", "g", "a", "sh", "sot", "fc", "fs", "yc", "rc"}]}
"""
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
DATA = Path(__file__).resolve().parent.parent / "data" / "espn_soccer"
SEASON_START = datetime(2026, 8, 1, tzinfo=timezone.utc)
UA = {"User-Agent": "Mozilla/5.0 (pl-stats personal app)"}
DEADLINE = [None]   # shared time budget for one pipeline run

STAT_NAMES = {"totalGoals": "g", "goalAssists": "a", "totalShots": "sh", "shotsOnTarget": "sot",
              "foulsCommitted": "fc", "foulsSuffered": "fs", "yellowCards": "yc", "redCards": "rc",
              "offsides": "off", "saves": "sv"}
TEAM_STATS = {"wonCorners": "c", "foulsCommitted": "f", "totalShots": "s", "shotsOnTarget": "st"}


def root(slug):
    return DATA if slug == "eng.1" else DATA / slug


def out_of_time():
    return DEADLINE[0] is not None and time.time() > DEADLINE[0]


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
    side = {c.get("homeAway"): c for c in cs}
    H, A = side.get("home") or {}, side.get("away") or {}
    out = {"id": ev_id, "date": comp.get("date"), "home": (H.get("team") or {}).get("displayName", ""),
           "away": (A.get("team") or {}).get("displayName", ""), "hs": num(H.get("score")), "as": num(A.get("score")),
           "formation": {}, "teams": {}, "players": []}
    for t in (s.get("boxscore") or {}).get("teams") or []:
        name = (t.get("team") or {}).get("displayName", "")
        v = {x.get("name"): num(x.get("displayValue")) for x in t.get("statistics") or []}
        rec = {k: int(v[n]) for n, k in TEAM_STATS.items() if n in v}
        rec["k"] = int(v.get("yellowCards", 0) + v.get("redCards", 0))
        out["teams"][name] = rec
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


def main(slug="eng.1", days_back=None, days_ahead=1, start=None):
    """Cache finished games for a league. Returns the upcoming events seen (for fixture lists)."""
    r = root(slug)
    (r / "games").mkdir(parents=True, exist_ok=True)
    (r / "days").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    day = (start or SEASON_START) if days_back is None else now - timedelta(days=days_back)
    fetched = new_games = 0
    upcoming = []
    while day <= now + timedelta(days=days_ahead):
        if out_of_time():
            print(f"ESPN {slug}: stopped for time, will carry on next run")
            break
        key = day.strftime("%Y%m%d")
        path = r / "days" / f"{key}.json"
        recent = day >= now - timedelta(days=3)
        if path.exists() and not recent:
            events = json.loads(path.read_text())
        else:
            sb = get(f"{BASE}/{slug}/scoreboard?dates={key}")
            fetched += 1
            if sb is None:
                day += timedelta(days=1)
                continue
            events = []
            for ev in sb.get("events") or []:
                st = ((ev.get("status") or {}).get("type") or {})
                comp = (ev.get("competitions") or [{}])[0]
                cs = {c.get("homeAway"): c for c in comp.get("competitors") or []}
                events.append({"id": ev.get("id"), "done": bool(st.get("completed")), "date": ev.get("date"),
                               "state": st.get("state"), "name": ev.get("name", ""),
                               "home": ((cs.get("home") or {}).get("team") or {}).get("displayName", ""),
                               "away": ((cs.get("away") or {}).get("team") or {}).get("displayName", ""),
                               "hs": (cs.get("home") or {}).get("score"), "as": (cs.get("away") or {}).get("score"),
                               "neutral": bool(comp.get("neutralSite"))})
            path.write_text(json.dumps(events))
        for ev in events:
            if not ev.get("done"):
                upcoming.append(ev)
            gpath = r / "games" / f"{ev['id']}.json"
            if ev.get("done") and not gpath.exists() and not out_of_time():
                s = get(f"{BASE}/{slug}/summary?event={ev['id']}")
                if s:
                    gpath.write_text(json.dumps(compact(ev["id"], s), separators=(",", ":")))
                    new_games += 1
        day += timedelta(days=1)
    total = len(list((r / "games").glob("*.json")))
    print(f"ESPN {slug}: {fetched} days checked, {new_games} new games, {total} games cached")
    return upcoming


def load_games(slug="eng.1"):
    g = root(slug) / "games"
    if not g.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(g.glob("*.json"))]


def load_days(slug, since=None):
    """Every event seen on the scoreboards (finished and upcoming)."""
    d = root(slug) / "days"
    out = []
    if d.exists():
        for p in sorted(d.glob("*.json")):
            if since and p.stem < since:
                continue
            out += json.loads(p.read_text())
    seen, uniq = set(), []
    for e in out:
        if e.get("id") not in seen:
            seen.add(e.get("id")); uniq.append(e)
    return uniq


if __name__ == "__main__":
    main()
