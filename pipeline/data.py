"""Load match history (Football-Data via datasets/football-datasets mirror) and the
current season (FPL fixtures). Names are normalised to the FPL spelling."""
import ast
import json
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
HIST_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
NAME_FIX = {"Man United": "Man Utd", "Tottenham": "Spurs", "Ipswich": "Ipswich Town",
            "Hull": "Hull City", "Coventry": "Coventry City", "Sheffield United": "Sheffield Utd",
            "Nott'm Forest": "Nott'm Forest"}


def load_history() -> pd.DataFrame:
    frames = []
    for s in HIST_SEASONS:
        d = pd.read_csv(RAW / f"season-{s}.csv")
        frames.append(pd.DataFrame({
            "season": s, "date": pd.to_datetime(d.Date, dayfirst=True, format="mixed"),
            "home": d.HomeTeam.replace(NAME_FIX), "away": d.AwayTeam.replace(NAME_FIX),
            "hg": d.FTHG, "ag": d.FTAG, "hs": d.HS, "as_": d.AS, "hst": d.HST, "ast": d.AST,
            "hf": d.HF, "af": d.AF, "hc": d.HC, "ac": d.AC,
            "hcards": d.HY + d.HR, "acards": d.AY + d.AR, "ref": d.Referee,
        }))
    return pd.concat(frames, ignore_index=True).sort_values("date", ignore_index=True)


def parse_stats(text):
    try:
        return json.loads(text)
    except Exception:
        return ast.literal_eval(text)


def load_current():
    fx = pd.read_csv(RAW / "fpl27-fixtures.csv")
    teams = pd.read_csv(RAW / "fpl27-teams.csv")
    name = dict(zip(teams.id, teams.name))
    rows = []
    for _, r in fx.iterrows():
        h_cards = a_cards = None
        scorers, carded = [], []
        if r.finished:
            h_cards = a_cards = 0
            for s in parse_stats(r.stats):
                if s["identifier"] in ("yellow_cards", "red_cards"):
                    h_cards += sum(x["value"] for x in s["h"])
                    a_cards += sum(x["value"] for x in s["a"])
                    carded += [x["element"] for x in s["h"] + s["a"]]
                if s["identifier"] == "goals_scored":
                    scorers += [x["element"] for x in s["h"] + s["a"] for _ in range(x["value"])]
        rows.append({
            "season": "2627", "gw": int(r.event),
            "date": pd.to_datetime(r.kickoff_time).tz_localize(None),
            "home": name[r.team_h], "away": name[r.team_a], "finished": bool(r.finished),
            "hg": r.team_h_score if r.finished else None, "ag": r.team_a_score if r.finished else None,
            "hcards": h_cards, "acards": a_cards,
            "scorers": scorers, "carded": carded, "players_known": bool(r.finished),
        })
    cur = pd.DataFrame(rows)
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hc", "ac", "ref"]:
        cur[c] = None
    for c in ["hg", "ag", "hcards", "acards"]:
        cur[c] = pd.to_numeric(cur[c])
    fd_path = RAW / "season-2627.csv"
    if fd_path.exists():  # free full match stats for this season
        fd = pd.read_csv(fd_path)
        key = {(h, a): i for i, (h, a) in enumerate(zip(cur.home, cur.away))}
        cols = {"hg": "FTHG", "ag": "FTAG", "hs": "HS", "as_": "AS", "hst": "HST", "ast": "AST",
                "hf": "HF", "af": "AF", "hc": "HC", "ac": "AC", "ref": "Referee"}
        cur = cur.astype({c: "object" for c in cols})
        matched = 0
        for _, r in fd.dropna(subset=["HomeTeam", "FTHG"]).iterrows():
            i = key.get((NAME_FIX.get(r.HomeTeam, r.HomeTeam), NAME_FIX.get(r.AwayTeam, r.AwayTeam)))
            if i is None:
                continue
            matched += 1
            for c, src in cols.items():
                cur.at[i, c] = r[src]
            cur.at[i, "hcards"] = r.HY + r.HR
            cur.at[i, "acards"] = r.AY + r.AR
            cur.at[i, "finished"] = True
        for c in ["hg", "ag", "hs", "as_", "hst", "ast", "hf", "af", "hc", "ac", "hcards", "acards"]:
            cur[c] = pd.to_numeric(cur[c], errors="coerce")
        print(f"Football-Data: {matched} of {len(fd)} matches merged")
    return cur, teams


# ---------------- API-Football (live) ----------------
import json
import re

API_CACHE = RAW.parent / "api"
API_NAMES = {
    "Manchester City": "Man City", "Manchester United": "Man Utd", "Tottenham": "Spurs",
    "Tottenham Hotspur": "Spurs", "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton", "Newcastle United": "Newcastle", "Leeds United": "Leeds",
    "Ipswich": "Ipswich Town", "Coventry": "Coventry City", "Hull": "Hull City", "Hull City": "Hull City",
    "West Ham United": "West Ham", "Leicester City": "Leicester", "Sheffield United": "Sheffield Utd",
    "AFC Bournemouth": "Bournemouth", "Luton Town": "Luton",
}
STAT_KEYS = {"Total Shots": "s", "Shots on Goal": "st", "Fouls": "f", "Corner Kicks": "c",
             "Yellow Cards": "y", "Red Cards": "r"}
FINISHED = {"FT", "AET", "PEN"}


def team_name(n):
    return API_NAMES.get(n, n)


def ref_name(r):
    """'Michael Oliver, England' -> 'M Oliver' (Football-Data spelling)."""
    if not r:
        return None
    r = r.split(",")[0].strip()
    parts = r.split()
    if len(parts) < 2:
        return r
    return f"{parts[0][0]} {' '.join(parts[1:])}"


def has_api():
    return (API_CACHE / "fixtures.json").exists()


def load_current_api():
    fixtures = json.loads((API_CACHE / "fixtures.json").read_text())
    rows, player_rows = [], []
    for f in fixtures:
        fid = f["fixture"]["id"]
        rnd = re.search(r"(\d+)$", f["league"]["round"] or "")
        h, a = team_name(f["teams"]["home"]["name"]), team_name(f["teams"]["away"]["name"])
        finished = f["fixture"]["status"]["short"] in FINISHED
        row = {"season": "2627", "gw": int(rnd.group(1)) if rnd else None, "fixture_id": fid,
               "date": pd.to_datetime(f["fixture"]["date"]).tz_convert(None),
               "home": h, "away": a, "finished": finished, "ref": ref_name(f["fixture"].get("referee")),
               "hg": f["goals"]["home"] if finished else None, "ag": f["goals"]["away"] if finished else None}
        cache = API_CACHE / f"{fid}.json"
        if finished and cache.exists():
            d = json.loads(cache.read_text())
            for side in d["statistics"]:
                pre = "h" if team_name(side["team"]["name"]) == h else "a"
                vals = {STAT_KEYS[s["type"]]: (s["value"] or 0) for s in side["statistics"] if s["type"] in STAT_KEYS}
                row[f"{pre}s" if pre == "h" else "as_"] = vals.get("s")
                row[f"{pre}st"] = vals.get("st")
                row[f"{pre}f"] = vals.get("f")
                row[f"{pre}c"] = vals.get("c")
                row[f"{pre}cards"] = (vals.get("y") or 0) + (vals.get("r") or 0)
            for side in d["players"]:
                t = team_name(side["team"]["name"])
                for p in side["players"]:
                    s = p["statistics"][0]
                    mins = s["games"]["minutes"] or 0
                    player_rows.append({
                        "fixture_id": fid, "gw": row["gw"], "date": row["date"], "team": t,
                        "opp": a if t == h else h, "pid": p["player"]["id"], "name": p["player"]["name"],
                        "position": {"G": "GKP", "D": "DEF", "M": "MID", "F": "FWD"}.get(s["games"]["position"], "-"),
                        "minutes": mins, "started": int(not s["games"].get("substitute", True)) if mins else 0,
                        "goals": s["goals"]["total"] or 0, "assists": s["goals"]["assists"] or 0,
                        "shots": s["shots"]["total"] or 0, "sot": s["shots"]["on"] or 0,
                        "fouls": s["fouls"]["committed"] or 0, "fouled": s["fouls"]["drawn"] or 0,
                        "yc": s["cards"]["yellow"] or 0, "rc": s["cards"]["red"] or 0,
                    })
        rows.append(row)
    cur = pd.DataFrame(rows)
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hc", "ac", "hcards", "acards", "hg", "ag"]:
        cur[c] = pd.to_numeric(cur.get(c), errors="coerce")
    # a finished match with no stats cached yet still has a result
    return cur, pd.DataFrame(player_rows)
