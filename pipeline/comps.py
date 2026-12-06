"""Every football competition apart from the Premier League.

League competitions (Championship, League One, League Two, La Liga, Serie A, Bundesliga) use the same
stat models as the Premier League, built from Football-Data's free match files, with player data from ESPN.

Cups (Champions League, Europa League, Conference League), MLS and internationals use Elo ratings
(ClubElo for European clubs, our own Elo for MLS and national teams) turned into goal expectations,
with corners/cards from the teams' own league numbers where we have them.

Writes app/comp_<ID>.json (same shape as app/data.json) and app/comps.json (an index for the home screen).
"""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import espn_soccer
from data import RAW
from model import STATS, StatModel, goal_markets, lines_near, match_distribution, over, total_pmf

APP = Path(__file__).resolve().parent.parent / "app"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"}
SEASONS = ["2324", "2425", "2526", "2627"]
CURRENT = "2627"
LABEL = {"goals": "Goals", "shots": "Shots", "sot": "Shots on target", "fouls": "Fouls", "corners": "Corners", "cards": "Cards"}

LEAGUES = {
    "E1": {"name": "Championship", "short": "Champ", "espn": "eng.2", "group": "England"},
    "E2": {"name": "League One", "short": "L1", "espn": "eng.3", "group": "England"},
    "E3": {"name": "League Two", "short": "L2", "espn": "eng.4", "group": "England"},
    "SP1": {"name": "La Liga", "short": "La Liga", "espn": "esp.1", "group": "Europe", "mirror": "la-liga"},
    "I1": {"name": "Serie A", "short": "Serie A", "espn": "ita.1", "group": "Europe", "mirror": "serie-a"},
    "D1": {"name": "Bundesliga", "short": "Bundes", "espn": "ger.1", "group": "Europe", "mirror": "bundesliga"},
}
CUPS = {
    "UCL": {"name": "Champions League", "short": "UCL", "espn": ["uefa.champions"], "group": "Cups", "total": 3.0, "default_elo": 1780},
    "UEL": {"name": "Europa League", "short": "UEL", "espn": ["uefa.europa"], "group": "Cups", "total": 2.8, "default_elo": 1650},
    "UECL": {"name": "Conference League", "short": "UECL", "espn": ["uefa.europa.conf"], "group": "Cups", "total": 2.8, "default_elo": 1520},
    "MLS": {"name": "MLS", "short": "MLS", "espn": ["usa.1"], "group": "Other", "total": 3.0, "default_elo": 1500},
    "INT": {"name": "Internationals", "short": "Intl", "group": "Other", "total": 2.5, "default_elo": 1500,
            "espn": ["fifa.friendly", "uefa.nations", "uefa.euroq", "fifa.worldq.uefa", "fifa.worldq.conmebol",
                     "fifa.worldq.concacaf", "fifa.worldq.afc", "fifa.worldq.caf", "uefa.euro", "fifa.world",
                     "conmebol.america", "caf.nations", "concacaf.gold"]},
}
DEFAULTS = {"shots": (12.5, 28.0), "sot": (4.3, None), "corners": (5.1, 15.0), "fouls": (11.0, None), "cards": (2.0, None)}


def r3(x):
    return round(float(x), 3)


def safe(v, d=None):
    try:
        f = float(v)
        return d if math.isnan(f) else f
    except (TypeError, ValueError):
        return d


def norm(s):
    s = unicodedata.normalize("NFD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    return [t for t in re.split(r"[^a-z0-9]+", s) if t]


DROP = {"fc", "cf", "afc", "sc", "ac", "as", "ss", "club", "de", "calcio", "cd", "ud", "sd", "rc", "rcd", "ca", "us", "the",
        "football", "fk", "sk", "bk", "if", "sv", "vfb", "vfl", "tsg", "1", "kv", "krc", "sporting", "united", "city"}
ALIAS = {"manchester city": "man city", "man city": "man city", "manchester united": "man utd", "man united": "man utd",
         "paris saint germain": "paris sg", "psg": "paris sg", "bayern munich": "bayern", "bayern munchen": "bayern",
         "inter milan": "inter", "internazionale": "inter", "ac milan": "milan", "atletico madrid": "atletico",
         "atl madrid": "atletico", "borussia dortmund": "dortmund", "bayer leverkusen": "leverkusen",
         "tottenham hotspur": "tottenham", "spurs": "tottenham", "newcastle united": "newcastle",
         "nottingham forest": "forest", "nott m forest": "forest", "eintracht frankfurt": "frankfurt", "ein frankfurt": "frankfurt",
         "sporting cp": "sporting cp", "sporting lisbon": "sporting cp", "psv eindhoven": "psv", "club brugge": "brugge",
         "red star belgrade": "crvena zvezda", "fk crvena zvezda": "crvena zvezda", "bodo glimt": "bodoe glimt",
         "olympiacos": "olympiakos", "athletic club": "bilbao", "athletic bilbao": "bilbao", "ath bilbao": "bilbao",
         "real sociedad": "sociedad", "rb leipzig": "leipzig", "rasenballsport leipzig": "leipzig", "borussia monchengladbach": "gladbach",
         "m gladbach": "gladbach", "wolverhampton wanderers": "wolves", "brighton and hove albion": "brighton",
         "west ham united": "west ham", "leeds united": "leeds", "ajax amsterdam": "ajax", "celta vigo": "celta",
         "real betis": "betis", "rayo vallecano": "vallecano", "fc copenhagen": "kobenhavn", "copenhagen": "kobenhavn",
         "fc twente": "twente", "az alkmaar": "alkmaar", "az": "alkmaar", "dinamo zagreb": "dinamo zagreb", "slavia prague": "slavia praha",
         "sparta prague": "sparta praha", "shakhtar donetsk": "shakhtar", "salzburg": "salzburg", "red bull salzburg": "salzburg",
         "fenerbahce": "fenerbahce", "galatasaray": "galatasaray", "besiktas": "besiktas", "young boys": "young boys",
         "united states": "usa", "usa": "usa", "south korea": "korea republic", "korea republic": "korea republic",
         "ivory coast": "cote d ivoire", "cote divoire": "cote d ivoire", "czechia": "czech republic", "turkiye": "turkey",
         "republic of ireland": "ireland", "ir iran": "iran", "china pr": "china", "cape verde islands": "cape verde",
         "la galaxy": "la galaxy", "lafc": "los angeles fc", "los angeles football club": "los angeles fc", "inter miami cf": "inter miami",
         "new york city fc": "new york city", "red bull new york": "new york red bulls", "ny red bulls": "new york red bulls",
         "atlanta united fc": "atlanta utd", "atlanta united": "atlanta utd", "st louis city sc": "st louis city", "d c united": "dc united",
         "sporting kansas city": "kansas city", "minnesota united fc": "minnesota", "minnesota united": "minnesota",
         "seattle sounders fc": "seattle sounders", "cf montreal": "montreal", "austin fc": "austin", "charlotte fc": "charlotte",
         "nashville sc": "nashville", "orlando city sc": "orlando city", "columbus crew": "columbus", "new england revolution": "new england",
         "san jose earthquakes": "san jose", "real salt lake": "salt lake", "toronto fc": "toronto", "vancouver whitecaps": "vancouver",
         "portland timbers": "portland", "houston dynamo fc": "houston dynamo", "chicago fire fc": "chicago fire", "fc dallas": "dallas",
         "ath madrid": "atletico", "espanol": "espanyol", "sheffield weds": "sheffield wednesday", "qpr": "queens park rangers",
         "west brom": "west bromwich albion", "bristol rvs": "bristol rovers", "peterboro": "peterborough united", "peterborough": "peterborough united",
         "mk dons": "milton keynes dons", "oxford": "oxford united", "nottm forest": "forest", "wolves": "wolves",
         "colorado rapids": "colorado", "fc cincinnati": "cincinnati", "philadelphia union": "philadelphia", "san diego fc": "san diego"}


def key(name):
    j = " ".join(norm(name))
    j = ALIAS.get(j, j)
    return j


def match_name(name, candidates):
    """Best candidate for a team name written differently (ESPN vs Football-Data vs ClubElo)."""
    k = key(name)
    ks = {c: key(c) for c in candidates}
    for c, kc in ks.items():
        if kc == k:
            return c
    a = set(k.split()) - DROP or set(k.split())
    best, bs = None, 0.0
    for c, kc in ks.items():
        b = set(kc.split()) - DROP or set(kc.split())
        if not a or not b:
            continue
        inter = len(a & b)
        sc = inter / len(a | b)
        if inter and (k.startswith(kc) or kc.startswith(k)):
            sc += 0.3
        if sc > bs:
            best, bs = c, sc
    return best if bs >= 0.5 else None


# ================================================================ downloads (run from fetch_api)
def get(url, timeout=60):
    try:
        r = requests.get(url, headers=UA, timeout=timeout)
        if r.status_code == 200 and r.content:
            return r
    except Exception:
        pass
    return None


def fetch_all(budget_minutes=16):
    start = time.time()
    espn_soccer.DEADLINE[0] = start + budget_minutes * 60
    for code, meta in LEAGUES.items():
        for s in SEASONS:
            p = RAW / f"{code}-{s}.csv"
            if p.exists() and s != CURRENT:
                continue
            r = get(f"https://www.football-data.co.uk/mmz4281/{s}/{code}.csv")
            if r is not None and r.content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
                p.write_bytes(r.content)
            elif meta.get("mirror") and not p.exists():
                r = get(f"https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/{meta['mirror']}/season-{s}.csv")
                if r is not None:
                    p.write_bytes(r.content)
            print(f"{meta['name']} {s}: {'ok' if p.exists() else 'missing'}")
    r = get("https://www.football-data.co.uk/new/USA.csv")
    if r is not None:
        (RAW / "fd-USA.csv").write_bytes(r.content)
    r = get(f"https://api.clubelo.com/{datetime.now(timezone.utc):%Y-%m-%d}")
    if r is not None and r.text.startswith("Rank"):
        (RAW / "clubelo.csv").write_bytes(r.content)
        print("ClubElo ratings saved")
    r = get("https://raw.githubusercontent.com/martj42/international_results/master/results.csv")
    if r is not None:
        (RAW / "intl-results.csv").write_bytes(r.content)
        print("International results saved")
    # ESPN: fixtures for every competition, player stats for the leagues
    for code, meta in LEAGUES.items():
        try:
            espn_soccer.main(meta["espn"], days_back=70, days_ahead=10)
        except Exception as e:
            print(f"ESPN {meta['espn']} failed: {e}")
    for code, meta in CUPS.items():
        for slug in meta["espn"]:
            try:
                espn_soccer.main(slug, days_back=40 if code != "INT" else 10, days_ahead=21 if code == "INT" else 14)
            except Exception as e:
                print(f"ESPN {slug} failed: {e}")
    print(f"Other competitions fetched in {time.time() - start:.0f}s")


# ================================================================ shared building blocks
def stat_block(m, home, away, ref=None):
    mh, ma, ph, pa = match_distribution(m, home, away, ref)
    tot = total_pmf(ph, pa)
    return {"home_exp": round(mh, 2), "away_exp": round(ma, 2),
            "total_lines": [{"line": l, "over": r3(over(tot, l))} for l in lines_near(mh + ma)],
            "home_lines": [{"line": l, "over": r3(over(ph, l))} for l in lines_near(mh, 2)],
            "away_lines": [{"line": l, "over": r3(over(pa, l))} for l in lines_near(ma, 2)]}


class FixedModel:
    """Stand-in for a stat model when a league has no data for that stat: fixed means, NB spread."""
    def __init__(self, mh, ma, k):
        self._m, self.dispersion, self.refs, self.teams = (mh, ma), k, [], []

    def mu(self, team, opp, home, ref=None):
        return self._m[0] if home else self._m[1]

    def pmf(self, mu, kmax=60):
        from scipy import stats
        k = np.arange(kmax + 1)
        if self.dispersion is None:
            return stats.poisson.pmf(k, mu)
        r = self.dispersion
        return stats.nbinom.pmf(k, r, r / (r + mu))


def pois(mu, n=11):
    k = np.arange(n)
    return np.exp(-mu) * mu ** k / np.array([math.factorial(int(i)) for i in k])


def goals_from_lambdas(lh, la):
    ph, pa = pois(lh, 15), pois(la, 15)
    g = goal_markets(ph, pa)
    g = {k: (r3(v) if not isinstance(v, list) else v) for k, v in g.items()}
    g["likely_scores"] = [{"score": s["score"], "p": r3(s["p"])} for s in g["likely_scores"]]
    return g


def fixture_full(models, home, away, ref=None):
    """Same block as build.fixture_block, tolerant of missing stats."""
    out = {"home": home, "away": away, "stats": {}}
    mh, ma, ph, pa = match_distribution(models["goals"], home, away)
    g = goal_markets(ph, pa)
    out["goals"] = {k: (r3(v) if not isinstance(v, list) else v) for k, v in g.items()}
    out["goals"]["likely_scores"] = [{"score": s["score"], "p": r3(s["p"])} for s in out["goals"]["likely_scores"]]
    for stat in STATS:
        out["stats"][stat] = {"label": LABEL[stat], **stat_block(models[stat], home, away, ref if stat in ("cards", "fouls") else None)}
    out["sim"] = {stat: [round(models[stat].mu(home, away, 1, ref), 3), round(models[stat].mu(away, home, 0, ref), 3),
                         None if models[stat].dispersion is None else round(float(models[stat].dispersion), 2)] for stat in STATS}
    return out


def table_from(results, teams):
    rows = {t: dict(team=t, p=0, w=0, d=0, l=0, gf=0, ga=0, pts=0, cards=0, cs=0, form=[]) for t in teams}
    for m in results.sort_values("date").itertuples():
        for side, opp, gf, ga, cards in ((m.home, m.away, m.hg, m.ag, m.hcards), (m.away, m.home, m.ag, m.hg, m.acards)):
            if side not in rows:
                continue
            r = rows[side]
            r["p"] += 1; r["gf"] += int(gf); r["ga"] += int(ga); r["cards"] += 0 if pd.isna(cards) else int(cards)
            r["cs"] += int(ga == 0)
            res = "W" if gf > ga else "D" if gf == ga else "L"
            r[{"W": "w", "D": "d", "L": "l"}[res]] += 1
            r["pts"] += {"W": 3, "D": 1, "L": 0}[res]
            r["form"].append({"res": res, "opp": opp, "score": f"{int(gf)}-{int(ga)}"})
    out = sorted(rows.values(), key=lambda r: (-r["pts"], -(r["gf"] - r["ga"]), -r["gf"]))
    for r in out:
        r["form"] = r["form"][-5:]
    return out


def team_rates(models, teams):
    out = {}
    for team in teams:
        opps = [t for t in teams if t != team]
        out[team] = {stat: {"for": round(float(np.mean([m.mu(team, o, h) for o in opps for h in (0, 1)])), 2),
                            "against": round(float(np.mean([m.mu(o, team, h) for o in opps for h in (0, 1)])), 2)}
                     for stat, m in models.items()}
    return out


# ================================================================ league competitions
def load_league(code):
    frames, raws = [], []
    for s in SEASONS:
        p = RAW / f"{code}-{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, encoding="utf-8-sig", on_bad_lines="skip").dropna(subset=["HomeTeam"])
        d = d.assign(season=s)
        raws.append(d)
        col = lambda c: d[c] if c in d.columns else np.nan
        frames.append(pd.DataFrame({
            "season": s, "date": pd.to_datetime(d.Date, dayfirst=True, format="mixed"),
            "home": d.HomeTeam, "away": d.AwayTeam, "hg": col("FTHG"), "ag": col("FTAG"),
            "hs": col("HS"), "as_": col("AS"), "hst": col("HST"), "ast": col("AST"), "hf": col("HF"), "af": col("AF"),
            "hc": col("HC"), "ac": col("AC"), "hcards": col("HY") + col("HR"), "acards": col("AY") + col("AR"),
            "ref": col("Referee"), "hthg": col("HTHG"), "htag": col("HTAG")}))
    if not frames:
        return None, None
    m = pd.concat(frames, ignore_index=True).sort_values("date", ignore_index=True)
    return m, pd.concat(raws, ignore_index=True)


def upcoming_fd(code, teams):
    """Next fixtures with odds from Football-Data, plus anything further ahead from ESPN's schedule."""
    out = {}
    p = RAW / "fd-fixtures.csv"
    now = datetime.now(timezone.utc)
    if p.exists():
        d = pd.read_csv(p, encoding="utf-8-sig")
        for r in d[d.Div == code].to_dict("records"):
            try:
                t = datetime.strptime(f"{r['Date']} {r.get('Time') or '15:00'}", "%d/%m/%Y %H:%M").replace(tzinfo=ZoneInfo("Europe/London"))
            except Exception:
                continue
            if t < now - timedelta(hours=3):
                continue
            out[(r["HomeTeam"], r["AwayTeam"])] = {"kickoff": t.astimezone(timezone.utc), "row": r}
    for ev in espn_soccer.load_days(LEAGUES[code]["espn"], since=now.strftime("%Y%m%d")):
        if ev.get("done"):
            continue
        h, a = match_name(ev.get("home", ""), teams), match_name(ev.get("away", ""), teams)
        if not h or not a or (h, a) in out:
            continue
        try:
            t = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
        except Exception:
            continue
        if now - timedelta(hours=3) <= t <= now + timedelta(days=9):
            out[(h, a)] = {"kickoff": t, "row": None, "espn": ev.get("id")}
    return out


def espn_players(slug, teams, fd_frame):
    """Player rows (same keys as the Premier League squads) from ESPN match stats, teams in Football-Data names."""
    games = espn_soccer.load_games(slug)
    if not games:
        return {}, False
    games.sort(key=lambda g: g.get("date") or "")
    tmap = {}
    team_games = defaultdict(list)
    for g in games:
        for side in ("home", "away"):
            n = g.get(side, "")
            if n not in tmap:
                tmap[n] = match_name(n, teams)
            if tmap[n]:
                team_games[tmap[n]].append(g["id"])
    P = {}
    POS = {"G": "GKP", "D": "DEF", "M": "MID", "F": "FWD"}
    for g in games:
        for p in g.get("players", []):
            team = tmap.get(p.get("team")) or match_name(p.get("team", ""), teams)
            if not team:
                continue
            k = (team, p["name"])
            r = P.setdefault(k, {"name": p["name"].split()[-1] if p["name"] else "?", "full": p["name"], "team": team,
                                  "pos": "MID", "games": {}, "mins": 0, "apps": 0, "starts": 0,
                                  **{x: 0 for x in ("g", "a", "sh", "sot", "fc", "fs", "yc", "rc")}})
            ab = (p.get("pos") or "M")[:1].upper()
            if ab in POS:
                r["pos"] = POS[ab] if not (ab == "D" and "M" in (p.get("pos") or "")) else "DEF"
            mins = (90 if not p.get("sub_out") else 68) if p.get("starter") else (22 if p.get("sub_in") else 0)
            r["games"][g["id"]] = (mins, int(bool(p.get("starter"))))
            r["mins"] += mins; r["apps"] += int(mins > 0); r["starts"] += int(bool(p.get("starter")))
            for x in ("g", "a", "sh", "sot", "fc", "fs", "yc", "rc"):
                r[x] += int(p.get(x, 0) or 0)
    out, pid = {}, 1
    for (team, _), r in sorted(P.items()):
        last = team_games[team][-5:]
        r["form"] = [r["games"].get(g, (0, 0))[0] for g in last]
        r["form_starts"] = [r["games"].get(g, (0, 0))[1] for g in last]
        r["xg"] = round(0.3 * r["sot"] + 0.04 * (r["sh"] - r["sot"]) * 0.7 + 0.3 * r["g"], 2)   # rough: no player xG for this league
        r["xa"] = float(r["a"])
        r.update(id=pid, status="a", chance=None, news="")
        del r["games"]
        out[pid] = r
        pid += 1
    return out, any(r["sh"] for r in out.values())


def build_league(code, pl_data=None):
    import extras
    meta = LEAGUES[code]
    allm, raw = load_league(code)
    if allm is None:
        print(f"{meta['name']}: no data files yet")
        return None
    done = allm.dropna(subset=["hg", "ag"])
    now = pd.Timestamp.now()
    models = {}
    for s in STATS:
        try:
            models[s] = StatModel(s).fit(done, now)
        except Exception:
            d = DEFAULTS.get(s, (1.3, None))
            models[s] = FixedModel(d[0] * 1.05, d[0] * 0.95, d[1])
    cur = done[done.season == CURRENT]
    teams = sorted(set(allm[allm.season == CURRENT].home) | set(allm[allm.season == CURRENT].away)) or sorted(set(cur.home))
    up = upcoming_fd(code, teams)
    hts = done.dropna(subset=["hthg"])
    share = float((hts.hthg + hts.htag).sum() / max((hts.hg + hts.ag).sum(), 1)) if len(hts) else 0.44
    players, has_espn = espn_players(meta["espn"], teams, done)
    by_team = defaultdict(list)
    for p in players.values():
        by_team[p["team"]].append(p)
    fd = raw.copy()
    fixtures = []
    for (h, a), u in sorted(up.items(), key=lambda kv: kv[1]["kickoff"]):
        r = u["row"]
        ref = r.get("Referee") if r is not None and isinstance(r.get("Referee"), str) else None
        ref = ref if ref in getattr(models["cards"], "refs", []) else None
        f = fixture_full(models, h, a, ref)
        f.update(kickoff=u["kickoff"].strftime("%Y-%m-%dT%H:%M:%SZ"), ref=ref, comp=code)
        f["halves"] = extras.halves(f["stats"]["goals"]["home_exp"], f["stats"]["goals"]["away_exp"], share)
        f["h2h"] = extras.h2h(done, h, a)
        f["splits"] = {"home": league_splits(fd, h), "away": league_splits(fd, a)}
        if players:
            f["props"], f["xi"] = extras.fixture_players(f, by_team, has_espn, models)
        if r is not None:
            o = odds_from_row(r)
            f["odds"] = {k: o[k] for k in ("b365", "best", "avg", "ah")}
            _, _, ph, pa = match_distribution(models["goals"], h, a)
            grid = np.outer(ph[:11], pa[:11]); grid /= grid.sum()
            f["value"] = extras.value_block(f, o, grid)
        fixtures.append(f)
    refs, ref_lg = extras.ref_profiles(fd.assign(season=fd.season)) if "Referee" in fd.columns and fd.Referee.notna().any() else ({}, {})
    season_fx = []
    num = lambda v: None if v is None or pd.isna(v) else int(v)
    cur_raw = {(r["HomeTeam"], r["AwayTeam"]): r for r in raw[raw.season == CURRENT].to_dict("records")}
    for m in allm[allm.season == CURRENT].itertuples():
        fin = not pd.isna(m.hg)
        sf = {"id": f"{code}|{m.home}|{m.away}", "gw": None, "kickoff": m.date.strftime("%Y-%m-%dT15:00:00Z"),
              "home": m.home, "away": m.away, "done": fin}
        if fin:
            sf["r"] = {"hg": num(m.hg), "ag": num(m.ag), "hc": num(m.hc), "ac": num(m.ac), "hk": num(m.hcards), "ak": num(m.acards),
                       "hs": num(m.hs), "as": num(m.as_), "hst": num(m.hst), "ast": num(m.ast), "hf": num(m.hf), "af": num(m.af)}
            rr = cur_raw.get((m.home, m.away))
            if rr is not None:
                sf["prices"] = extras.match_prices(rr)
        season_fx.append(sf)
    for f in fixtures:
        season_fx.append({"id": f"{code}|{f['home']}|{f['away']}", "gw": None, "kickoff": f["kickoff"], "home": f["home"], "away": f["away"], "done": False})
    keep = ("id", "name", "full", "pos", "status", "news", "chance", "mins", "apps", "starts", "g", "a", "xg", "xa",
            "yc", "rc", "sh", "sot", "fc", "fs", "form", "form_starts")
    data = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"), "comp": code, "name": meta["name"],
        "season": "2026/27", "kind": "league", "espn": meta["espn"],
        "source_note": f"Match stats{', referees' if refs else ''} and bookmaker odds from Football-Data; lineups and player stats from ESPN.",
        "fixtures": fixtures, "table": table_from(cur, teams), "teams": team_rates(models, teams), "players": [],
        "season_fixtures": season_fx, "squads": {t: sorted([{k: p[k] for k in keep if k in p} for p in ps],
                                                          key=lambda p: (["GKP", "DEF", "MID", "FWD"].index(p["pos"]), -p["mins"]))
                                                 for t, ps in by_team.items()},
        "refs": refs, "ref_league": ref_lg, "xg": extras.xg_table(fd) if "HxG" in fd.columns else {},
        "player_stats_source": "espn" if has_espn else "none", "squad_gws": [],
    }
    try:
        data["value_check"] = extras.value_check(done, fd)
    except Exception as e:
        print(f"{meta['name']} value check failed: {e}")
    write(code, data)
    print(f"{meta['name']}: {len(fixtures)} fixtures, {len(teams)} teams, {len(players)} players")
    return data


def league_splits(fd, team):
    import extras
    try:
        return extras.splits(fd, team)
    except Exception:
        return {}


def odds_from_row(r):
    g = lambda c: safe(r.get(c))
    return {"ref": r.get("Referee") if isinstance(r.get("Referee"), str) else None,
            "b365": {"H": g("B365H"), "D": g("B365D"), "A": g("B365A"), "O25": g("B365>2.5"), "U25": g("B365<2.5"), "AHH": g("B365AHH"), "AHA": g("B365AHA")},
            "best": {"H": g("MaxH"), "D": g("MaxD"), "A": g("MaxA"), "O25": g("Max>2.5"), "U25": g("Max<2.5"), "AHH": g("MaxAHH"), "AHA": g("MaxAHA")},
            "avg": {"H": g("AvgH"), "D": g("AvgD"), "A": g("AvgA"), "O25": g("Avg>2.5"), "U25": g("Avg<2.5"), "AHH": g("AvgAHH"), "AHA": g("AvgAHA")},
            "ah": g("AHh")}


# ================================================================ Elo competitions
def elo_lambdas(eh, ea, total, home_adv=50):
    """Goal expectations whose win/draw chances match the Elo expectation."""
    E = 1 / (1 + 10 ** (-(eh + home_adv - ea) / 400))
    lo, hi = -total + 0.1, total - 0.1
    for _ in range(40):
        s = (lo + hi) / 2
        lh, la = (total + s) / 2, (total - s) / 2
        g = np.outer(pois(lh, 12), pois(la, 12))
        e = np.tril(g, -1).sum() + 0.5 * np.trace(g)
        lo, hi = (s, hi) if e < E else (lo, s)
    s = (lo + hi) / 2
    return (total + s) / 2, (total - s) / 2


def own_elo(rows, k_of, home_adv=100):
    """rows: (date, home, away, hg, ag, neutral, tournament) sorted by date -> {team: elo}"""
    R = defaultdict(lambda: 1500.0)
    for d, h, a, hg, ag, neutral, t in rows:
        dr = R[h] + (0 if neutral else home_adv) - R[a]
        E = 1 / (1 + 10 ** (-dr / 400))
        W = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        gd = abs(hg - ag)
        G = 1 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = k_of(t) * G * (W - E)
        R[h] += delta; R[a] -= delta
    return dict(R)


def team_stats_lookup(league_data):
    """Domestic per-game stat rates for every club we model, keyed by a normalised name."""
    out = {}
    for d in league_data:
        for t, r in (d.get("teams") or {}).items():
            out[t] = r
    return out


def stats_for(h, a, lh, la, lookup):
    """Expected team stats for an Elo game: the teams' own league numbers when we have them."""
    names = list(lookup.keys())
    th, ta = match_name(h, names), match_name(a, names)
    out = {}
    share = lh / max(lh + la, 0.01)
    for st, (avg, k) in DEFAULTS.items():
        if th and ta and st in lookup[th] and st in lookup[ta]:
            mh = (lookup[th][st]["for"] + lookup[ta][st]["against"]) / 2
            ma = (lookup[ta][st]["for"] + lookup[th][st]["against"]) / 2
        elif st in ("fouls", "cards"):
            mh, ma = avg * 0.97, avg * 1.03
        else:
            tot = avg * 2
            mh, ma = tot * (0.5 + 0.6 * (share - 0.5)), tot * (0.5 - 0.6 * (share - 0.5))
        out[st] = (mh, ma, k)
    return out


def elo_fixture(h, a, eh, ea, total, home_adv, lookup, comp):
    import extras
    lh, la = elo_lambdas(eh, ea, total, home_adv)
    f = {"home": h, "away": a, "comp": comp, "elo": [round(eh), round(ea)], "goals": goals_from_lambdas(lh, la), "stats": {}}
    st = stats_for(h, a, lh, la, lookup)
    f["sim"] = {"goals": [round(lh, 3), round(la, 3), None]}
    f["stats"]["goals"] = {"label": "Goals", **stat_block(FixedModel(lh, la, None), h, a)}
    for s, (mh, ma, k) in st.items():
        f["stats"][s] = {"label": LABEL[s], **stat_block(FixedModel(mh, ma, k), h, a)}
        f["sim"][s] = [round(mh, 3), round(ma, 3), k]
    f["halves"] = extras.halves(lh, la, 0.44)
    return f


def espn_results(slugs, since_days=60):
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y%m%d")
    evs = []
    for s in slugs:
        for e in espn_soccer.load_days(s, since=since):
            e["slug"] = s
            evs.append(e)
    games = {}
    for s in slugs:
        for g in espn_soccer.load_games(s):
            games[g["id"]] = g
    return evs, games


def season_fixture_from_event(code, e, games):
    sf = {"id": f"{code}|{e['home']}|{e['away']}", "gw": None, "kickoff": e.get("date"), "home": e["home"], "away": e["away"], "done": bool(e.get("done"))}
    if e.get("done"):
        g = games.get(e["id"], {})
        th, ta = (g.get("teams") or {}).get(e["home"], {}), (g.get("teams") or {}).get(e["away"], {})
        sf["r"] = {"hg": int(safe(e.get("hs"), safe(g.get("hs"), 0))), "ag": int(safe(e.get("as"), safe(g.get("as"), 0))),
                   "hc": th.get("c"), "ac": ta.get("c"), "hk": th.get("k"), "ak": ta.get("k"), "hs": th.get("s"), "as": ta.get("s"),
                   "hst": th.get("st"), "ast": ta.get("st"), "hf": th.get("f"), "af": ta.get("f")}
    return sf


def build_elo_comp(code, league_data):
    meta = CUPS[code]
    evs, games = espn_results(meta["espn"])
    now = datetime.now(timezone.utc)
    # ratings
    if code in ("UCL", "UEL", "UECL"):
        p = RAW / "clubelo.csv"
        if not p.exists():
            print(f"{meta['name']}: no ClubElo ratings yet")
            return None
        ce = pd.read_csv(p)
        ratings = dict(zip(ce.Club, ce.Elo))
        home_adv = 50
    elif code == "MLS":
        p = RAW / "fd-USA.csv"
        rows = []
        if p.exists():
            d = pd.read_csv(p, encoding="utf-8-sig")
            d = d[d.League.astype(str).str.contains("MLS", case=False)] if "League" in d.columns else d
            d["dt"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
            d = d.dropna(subset=["HG", "AG"]).sort_values("dt")
            rows = [(r.dt, r.Home, r.Away, r.HG, r.AG, False, "MLS") for r in d.itertuples()]
        ratings = own_elo(rows, lambda t: 25, home_adv=70) if rows else {}
        home_adv = 70
    else:
        p = RAW / "intl-results.csv"
        if not p.exists():
            print("Internationals: no results file yet")
            return None
        d = pd.read_csv(p).sort_values("date")
        hist = d.dropna(subset=["home_score", "away_score"])
        def k_of(t):
            t = str(t)
            return 60 if t == "FIFA World Cup" else 50 if any(x in t for x in ("Euro", "Copa", "African Cup", "Asian Cup", "Gold Cup")) and "qualification" not in t \
                else 40 if ("qualification" in t or "Nations League" in t) else 20
        rows = [(r.date, r.home_team, r.away_team, r.home_score, r.away_score, bool(r.neutral), r.tournament) for r in hist.itertuples()]
        ratings = own_elo(rows, k_of, home_adv=100)
        home_adv = 100
    names = list(ratings.keys())
    lookup = team_stats_lookup(league_data)
    fixtures, seen = [], set()
    for e in sorted(evs, key=lambda e: e.get("date") or ""):
        if e.get("done") or not e.get("home"):
            continue
        try:
            t = datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
        except Exception:
            continue
        if not (now - timedelta(hours=3) <= t <= now + timedelta(days=21 if code == "INT" else 10)):
            continue
        k = (e["home"], e["away"])
        if k in seen:
            continue
        seen.add(k)
        rh, ra = match_name(e["home"], names), match_name(e["away"], names)
        eh = ratings.get(rh, meta["default_elo"]) if rh else meta["default_elo"]
        ea = ratings.get(ra, meta["default_elo"]) if ra else meta["default_elo"]
        f = elo_fixture(e["home"], e["away"], eh, ea, meta["total"], 0 if e.get("neutral") else home_adv, lookup, code)
        f["kickoff"] = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        f["espn_id"], f["slug"] = e["id"], e.get("slug")
        f["rated"] = bool(rh and ra)
        fixtures.append(f)
    season_fx = [season_fixture_from_event(code, e, games) for e in evs if e.get("home")]
    data = {"generated": now.isoformat(timespec="minutes"), "comp": code, "name": meta["name"], "season": "2026/27",
            "kind": "elo", "espn": meta["espn"][0], "slugs": meta["espn"],
            "source_note": {"UCL": "Team strength from ClubElo ratings", "UEL": "Team strength from ClubElo ratings",
                            "UECL": "Team strength from ClubElo ratings", "MLS": "Team strength from Elo ratings built from MLS results (Football-Data)",
                            "INT": "Team strength from Elo ratings built from every international result since 1872"}[code]
                           + "; corners, cards and shots from the clubs' own league numbers where available, otherwise typical values. Fixtures and results from ESPN.",
            "fixtures": fixtures, "table": [], "teams": {}, "players": [], "season_fixtures": season_fx, "squads": {},
            "refs": {}, "ref_league": {}, "xg": {}, "player_stats_source": "none",
            "ratings_top": sorted([[n, round(v)] for n, v in ratings.items()], key=lambda x: -x[1])[:40]}
    write(code, data)
    print(f"{meta['name']}: {len(fixtures)} fixtures ({sum(f['rated'] for f in fixtures)} with both teams rated), {len(season_fx)} recent games")
    return data


# ================================================================ output
def write(code, data):
    (APP / f"comp_{code}.json").write_text(json.dumps(data, separators=(",", ":"), default=float))


def index_entry(code, d):
    up = []
    for f in d.get("fixtures", []):
        g = f["goals"]
        up.append({"home": f["home"], "away": f["away"], "kickoff": f.get("kickoff"), "pH": g["home_win"], "pD": g["draw"], "pA": g["away_win"],
                   "o25": g["over_2_5"], "btts": g["btts"],
                   "value": [{k: v[k] for k in ("key", "label", "odds", "edge", "b365", "model", "market", "p")} for v in f.get("value", []) if v.get("edge", 0) >= 0.01]})
    meta = {**LEAGUES, **CUPS}.get(code, {"name": "Premier League", "short": "PL", "group": "England"})
    return {"id": code, "name": meta["name"], "short": meta["short"], "group": meta["group"], "generated": d.get("generated"),
            "upcoming": up}


def build_all(pl_data):
    """Called at the end of build.py with the Premier League data (for cross-competition team stats)."""
    t0 = time.time()
    leagues, index = [pl_data], {"generated": datetime.now(timezone.utc).isoformat(timespec="minutes"), "comps": [index_entry("PL", pl_data)]}
    for code in LEAGUES:
        try:
            d = build_league(code)
            if d:
                leagues.append(d)
                index["comps"].append(index_entry(code, d))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"{LEAGUES[code]['name']} failed: {e}")
    for code in CUPS:
        try:
            d = build_elo_comp(code, leagues)
            if d:
                index["comps"].append(index_entry(code, d))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"{CUPS[code]['name']} failed: {e}")
    (APP / "comps.json").write_text(json.dumps(index, separators=(",", ":"), default=float))
    print(f"Other competitions built in {time.time() - t0:.0f}s")
