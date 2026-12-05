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


FD_URL = "https://www.football-data.co.uk/mmz4281/{s}/E0.csv"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch_football_data():
    """Free match stats (shots, SOT, fouls, corners, cards, referee) for this season."""
    code = f"{SEASON % 100:02d}{(SEASON + 1) % 100:02d}"  # 2026 -> "2627"
    try:
        r = requests.get(FD_URL.format(s=code), timeout=60)
        r.raise_for_status()
        if not r.text.startswith(("Div", "\ufeffDiv")):
            raise ValueError("unexpected file format")
        (RAW / f"season-{code}.csv").write_bytes(r.content)
        print(f"Football-Data {code}: {r.text.count(chr(10)) - 1} matches saved")
    except Exception as e:
        print(f"Football-Data download failed ({e}) - keeping the previous copy")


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
    fetch_football_data()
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
