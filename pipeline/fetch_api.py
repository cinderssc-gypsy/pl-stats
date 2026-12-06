"""Fetch this season's Premier League data from API-Football.

Works with a key from dashboard.api-football.com or from RapidAPI.
Only matches not already cached are fetched (about 2 requests each),
so a normal day stays well inside the free 100 requests.
"""
import json
import os
import sys
import time
from pathlib import Path

import requests

LEAGUE = 39
SEASON = int(os.environ.get("PL_SEASON", "2026"))  # 2026 = the 2026/27 season
BUDGET = int(os.environ.get("API_BUDGET", "90"))
CACHE = Path(__file__).resolve().parent.parent / "data" / "api"
FINISHED = {"FT", "AET", "PEN"}
ROUTES = [
    ("API-Football direct", "https://v3.football.api-sports.io",
     lambda k: {"x-apisports-key": k}),
    ("RapidAPI", "https://api-football-v1.p.rapidapi.com/v3",
     lambda k: {"x-rapidapi-key": k, "x-rapidapi-host": "api-football-v1.p.rapidapi.com"}),
]


class KeyRejected(Exception):
    pass


class PlanLimit(Exception):
    pass


UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"}
FPL = "https://fantasy.premierleague.com/api"


def fetch_fpl():
    """Official Fantasy Premier League data: fixtures, results, cards, player minutes,
    goals, xG and injury flags. Written in the same CSV shapes the pipeline reads."""
    import csv
    get = lambda path: requests.get(f"{FPL}/{path}", headers=UA, timeout=60)
    try:
        boot = get("bootstrap-static/").json()
        fixtures = get("fixtures/").json()
    except Exception as e:
        print(f"FPL download failed ({e}) - keeping the previous copy")
        return
    pos = {t["id"]: t["singular_name_short"] for t in boot["element_types"]}
    team = {t["id"]: t["name"] for t in boot["teams"]}
    with open(RAW / "fpl27-teams.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "name", "short_name"])
        for t in boot["teams"]:
            w.writerow([t["id"], t["name"], t["short_name"]])
    with open(RAW / "fpl27-players_raw.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "first_name", "second_name", "web_name", "team", "status",
                                       "element_type", "news", "chance_next", "chance_this", "now_cost"])
        for e in boot["elements"]:
            w.writerow([e["id"], e["first_name"], e["second_name"], e["web_name"], e["team"], e["status"],
                        pos.get(e.get("element_type"), ""), (e.get("news") or "").replace("\n", " "),
                        e.get("chance_of_playing_next_round"), e.get("chance_of_playing_this_round"), e.get("now_cost")])
    with open(RAW / "fpl27-fixtures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "event", "finished", "kickoff_time", "team_h", "team_a", "team_h_score", "team_a_score", "stats"])
        for x in fixtures:
            if x.get("event") is None:
                continue  # postponed, not yet rescheduled
            w.writerow([x["id"], x["event"], x["finished"], x["kickoff_time"], x["team_h"], x["team_a"],
                        x["team_h_score"], x["team_a_score"], json.dumps(x.get("stats", []))])
    # per-gameweek player stats (cached; the latest two gameweeks are always refreshed)
    live_dir = RAW / "fpl_live"; live_dir.mkdir(exist_ok=True)
    done_events = [ev["id"] for ev in boot["events"] if ev["finished"] or ev["is_current"]]
    els = {e["id"]: e for e in boot["elements"]}
    fx_by_event = {}
    for x in fixtures:
        fx_by_event.setdefault(x.get("event"), []).append(x)
    rows = []
    for gw in done_events:
        path = live_dir / f"{gw}.json"
        if not path.exists() or gw >= max(done_events) - 1:
            try:
                path.write_text(get(f"event/{gw}/live/").text)
            except Exception as e:
                print(f"FPL GW{gw} live failed ({e})")
                if not path.exists():
                    continue
        for el in json.loads(path.read_text())["elements"]:
            e = els.get(el["id"]); st = el["stats"]
            if not e:
                continue
            rows.append({"name": f"{e['first_name']} {e['second_name']}", "position": pos[e["element_type"]],
                         "team": team[e["team"]], "element": el["id"], "GW": gw,
                         "minutes": st.get("minutes", 0), "goals_scored": st.get("goals_scored", 0),
                         "assists": st.get("assists", 0), "expected_goals": float(st.get("expected_goals") or 0),
                         "expected_assists": float(st.get("expected_assists") or 0),
                         "yellow_cards": st.get("yellow_cards", 0), "red_cards": st.get("red_cards", 0),
                         "starts": st.get("starts", 0), "defensive_contribution": st.get("defensive_contribution", 0)})
    if rows:
        with open(RAW / "fpl-2026-27.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"FPL: {sum(x['finished'] for x in fixtures)} finished matches, {len(done_events)} gameweeks of player data")


FD_URL = "https://www.football-data.co.uk/mmz4281/{s}/E0.csv"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch_football_data():
    """Free match stats (shots, SOT, fouls, corners, cards, referee) for this season."""
    code = f"{SEASON % 100:02d}{(SEASON + 1) % 100:02d}"  # 2026 -> "2627"
    try:
        r = requests.get(FD_URL.format(s=code), timeout=60, headers=UA)
        print(f"Football-Data {code}: HTTP {r.status_code}, {len(r.content)} bytes")
        r.raise_for_status()
        if not r.content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
            raise ValueError(f"unexpected file start: {r.content[:60]!r}")
        (RAW / f"season-{code}.csv").write_bytes(r.content)
        print(f"Football-Data {code}: {r.text.count(chr(10)) - 1} matches saved")
    except Exception as e:
        print(f"Football-Data download failed ({e}) - keeping the previous copy")


def fetch_fd_fixtures():
    """Upcoming matches with bookmaker odds (and referees once appointed) from Football-Data."""
    try:
        r = requests.get("https://www.football-data.co.uk/fixtures.csv", timeout=60, headers=UA)
        r.raise_for_status()
        if not r.content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
            raise ValueError(f"unexpected file start: {r.content[:60]!r}")
        (RAW / "fd-fixtures.csv").write_bytes(r.content)
        print(f"Football-Data fixtures with odds: {r.text.count(chr(10)) - 1} rows saved")
    except Exception as e:
        print(f"Football-Data fixtures download failed ({e}) - odds will be missing")


class Client:
    def __init__(self, key):
        self.key = key
        self.used = 0
        self.route = None

    def _call(self, base, headers, path, params):
        self.used += 1
        r = requests.get(f"{base}/{path}", headers=headers, params=params, timeout=30)
        if r.status_code in (401, 403):
            raise KeyRejected(f"HTTP {r.status_code}: {r.text[:200]}")
        r.raise_for_status()
        body = r.json()
        errs = body.get("errors")
        if errs:
            text = json.dumps(errs)
            if '"plan"' in text.lower():
                raise PlanLimit(text)
            if any(w in text.lower() for w in ("token", "key", "subscri", "access")):
                raise KeyRejected(text)
            if "ratelimit" in text.lower():
                print("rate limit hit - waiting 60s")
                time.sleep(60)
                return self._call(base, headers, path, params)
            raise RuntimeError(f"API error on {path}: {text}")
        time.sleep(6.5)  # free plan: 10 requests a minute
        return body["response"]

    def get(self, path, **params):
        if self.used >= BUDGET:
            raise RuntimeError("daily request budget reached")
        if self.route:
            name, base, hdr = self.route
            return self._call(base, hdr(self.key), path, params)
        problems = []
        for route in ROUTES:
            name, base, hdr = route
            try:
                out = self._call(base, hdr(self.key), path, params)
                self.route = route
                print(f"connected via {name}")
                return out
            except PlanLimit:
                raise
            except (KeyRejected, requests.RequestException) as e:
                problems.append(f"{name}: {e}")
        sys.exit("Your API key was not accepted.\n" + "\n".join(problems) +
                 "\nCheck the API_FOOTBALL_KEY secret holds only the key, with no spaces.")


def diagnose(key):
    """Ask API-Football about the account (free call, doesn't use the daily quota)."""
    try:
        r = requests.get("https://v3.football.api-sports.io/status",
                         headers={"x-apisports-key": key}, timeout=30)
        body = r.json()
        acct = body.get("response") or {}
        if isinstance(acct, dict) and acct.get("subscription"):
            sub, req = acct["subscription"], acct.get("requests", {})
            print(f"account OK: plan={sub.get('plan')} active={sub.get('active')} "
                  f"requests today={req.get('current')}/{req.get('limit_day')}")
        else:
            print(f"status check: HTTP {r.status_code}, errors={body.get('errors')}")
    except Exception as e:
        print(f"status check failed: {e}")


def main():
    try:
        import nba_fetch
        nba_fetch.main()
    except Exception as e:  # NBA problems must never stop the football update
        print(f"NBA fetch failed: {e}")
    fetch_fpl()
    fetch_football_data()
    fetch_fd_fixtures()
    try:
        import espn_soccer
        espn_soccer.main()
    except Exception as e:  # player shots/fouls are a bonus; never stop the update
        print(f"ESPN soccer fetch failed: {e}")
    try:
        import comps
        comps.fetch_all()
    except Exception as e:
        print(f"Other competitions fetch failed: {e}")
    try:
        import f1
        f1.fetch()
    except Exception as e:
        print(f"F1 fetch failed: {e}")
    key = (os.environ.get("API_FOOTBALL_KEY") or "").strip().strip('"').strip("'")
    if not key:
        print("API_FOOTBALL_KEY not set - skipping API fetch (sample data will be used)")
        return
    hexish = all(ch in "0123456789abcdefABCDEF" for ch in key)
    print(f"key loaded ({len(key)} characters, {'letters a-f and digits only' if hexish else 'contains characters other than a-f/0-9 - likely a copy error'})")
    diagnose(key)
    CACHE.mkdir(parents=True, exist_ok=True)
    c = Client(key)
    try:
        fixtures = c.get("fixtures", league=LEAGUE, season=SEASON)
    except PlanLimit as e:
        print(f"API-Football: your key works, but the free plan doesn't cover this season ({e}).")
        print("Using free Football-Data + FPL data instead. Player shots/fouls need a paid API-Football plan.")
        return
    if not fixtures:
        sys.exit(f"No fixtures returned for season {SEASON}. "
                 "The free plan may not include it - check your API-Football dashboard.")
    (CACHE / "fixtures.json").write_text(json.dumps(fixtures))
    todo = sorted((f for f in fixtures if f["fixture"]["status"]["short"] in FINISHED
                   and not (CACHE / f"{f['fixture']['id']}.json").exists()),
                  key=lambda f: f["fixture"]["date"])
    print(f"{len(fixtures)} fixtures, {len(todo)} finished matches not yet cached")
    done = 0
    for f in todo:
        fid = f["fixture"]["id"]
        try:
            stats = c.get("fixtures/statistics", fixture=fid)
            players = c.get("fixtures/players", fixture=fid)
        except RuntimeError as e:
            print(f"stopping: {e}")
            break
        (CACHE / f"{fid}.json").write_text(json.dumps({"statistics": stats, "players": players}))
        done += 1
    print(f"cached {done} matches using {c.used} requests; {len(todo) - done} left for the next run")


if __name__ == "__main__":
    main()
