"""Fetch NBA games, box scores and injuries from ESPN's public JSON feeds (no key).

Cache (committed by the workflow):
  data/nba/days/YYYYMMDD.json   compact scoreboard for each date
  data/nba/games/<id>.json      compact box score for each finished game
  data/nba/injuries.json        latest injury list for teams playing soon
Only new or recent dates are re-downloaded, so a daily run is ~20-40 requests.
"""
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ROOT = Path(__file__).resolve().parent.parent / "data" / "nba"
SEASON_START = date(2026, 10, 15)   # 2026/27 regular season starts in late October
AHEAD_DAYS = 7
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"}
S = requests.Session()
S.headers.update(UA)


def get(url, **params):
    for attempt in range(3):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                time.sleep(0.25)
                return r.json()
            print(f"  HTTP {r.status_code} for {url} {params}")
        except Exception as e:
            print(f"  {e} for {url}")
        time.sleep(2 + attempt * 3)
    return None


def team_of(comp):
    t = comp.get("team", {})
    return {"abbr": t.get("abbreviation"), "name": t.get("displayName"), "short": t.get("shortDisplayName") or t.get("name")}


def compact_day(sb):
    out = []
    for ev in (sb or {}).get("events", []):
        stype = (ev.get("season") or {}).get("type")
        if stype == 1:   # pre-season
            continue
        comp = (ev.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        st = (ev.get("status") or {}).get("type") or {}
        num = lambda c: int(c["score"]) if str(c.get("score", "")).isdigit() else None
        out.append({"id": ev["id"], "date": ev.get("date"), "type": stype, "done": bool(st.get("completed")),
                    "state": st.get("state"), "home": team_of(teams["home"]), "away": team_of(teams["away"]),
                    "hs": num(teams["home"]), "as": num(teams["away"])})
    return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def made(v):
    """'7-19' -> (7, 19)"""
    try:
        a, b = str(v).split("-")
        return int(a), int(b)
    except Exception:
        return 0, 0


def compact_box(summary, game):
    players = []
    for side in (summary.get("boxscore") or {}).get("players", []):
        abbr = (side.get("team") or {}).get("abbreviation")
        st = (side.get("statistics") or [{}])[0]
        names = st.get("names") or st.get("labels") or []
        idx = {n: i for i, n in enumerate(names)}
        for a in st.get("athletes", []):
            ath = a.get("athlete") or {}
            s = a.get("stats") or []
            g = lambda k: s[idx[k]] if k in idx and idx[k] < len(s) else None
            dnp = bool(a.get("didNotPlay")) or not s
            fgm, fga = made(g("FG"))
            tpm, tpa = made(g("3PT"))
            ftm, fta = made(g("FT"))
            players.append({
                "id": ath.get("id"), "name": ath.get("displayName"), "short": ath.get("shortName"),
                "pos": (ath.get("position") or {}).get("abbreviation"), "team": abbr,
                "starter": bool(a.get("starter")), "dnp": dnp, "reason": a.get("reason") if dnp else None,
                "min": num(g("MIN")), "pts": num(g("PTS")), "reb": num(g("REB")), "ast": num(g("AST")),
                "tpm": tpm, "tpa": tpa, "fga": fga, "fta": fta, "stl": num(g("STL")), "blk": num(g("BLK")),
                "tov": num(g("TO")), "oreb": num(g("OREB")), "dreb": num(g("DREB")),
            })
    return {**game, "players": players}


def main():
    (ROOT / "days").mkdir(parents=True, exist_ok=True)
    (ROOT / "games").mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    d, calls = SEASON_START, 0
    all_games = []
    while d <= today + timedelta(days=AHEAD_DAYS):
        key = d.strftime("%Y%m%d")
        path = ROOT / "days" / f"{key}.json"
        cached = json.loads(path.read_text()) if path.exists() else None
        settled = cached is not None and all(g["done"] for g in cached) and d < today - timedelta(days=1)
        if not settled:
            sb = get(f"{BASE}/scoreboard", dates=key)
            calls += 1
            if sb is not None:
                cached = compact_day(sb)
                path.write_text(json.dumps(cached))
        all_games += cached or []
        d += timedelta(days=1)
    new = 0
    for g in all_games:
        gp = ROOT / "games" / f"{g['id']}.json"
        if g["done"] and not gp.exists():
            summ = get(f"{BASE}/summary", event=g["id"])
            calls += 1
            if summ:
                box = compact_box(summ, g)
                if box["players"]:
                    gp.write_text(json.dumps(box, separators=(",", ":")))
                    new += 1
    # injuries: from the pre-game summaries of games in the next two days
    inj, soon = {}, [g for g in all_games if not g["done"] and g["date"] and
                     datetime.fromisoformat(g["date"].replace("Z", "+00:00")).date() <= today + timedelta(days=2)]
    for g in soon:
        summ = get(f"{BASE}/summary", event=g["id"])
        calls += 1
        for team in (summ or {}).get("injuries", []):
            abbr = (team.get("team") or {}).get("abbreviation")
            for i in team.get("injuries", []):
                name = (i.get("athlete") or {}).get("displayName")
                if name:
                    det = i.get("details") if isinstance(i.get("details"), dict) else {}
                    inj[name] = {"team": abbr, "status": i.get("status"), "detail": det.get("type") or ""}
    if soon:
        (ROOT / "injuries.json").write_text(json.dumps(inj))
    print(f"NBA: {len(all_games)} games on the calendar, {new} new box scores, {len(inj)} injury notes, {calls} requests")


if __name__ == "__main__":
    main()
