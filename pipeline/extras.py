"""Extra football data for the app, added on top of build.py's output:

* predicted XI, injuries/doubts and the full squad sheet for each team (FPL)
* player props per fixture (score, assist, card, shots, shots on target, fouls)
  using ESPN player stats when available, otherwise estimated from FPL xG
* inputs for the in-app match simulator (expected counts + dispersion per stat)
* half-time / second-half goal markets
* bookmaker odds (Football-Data fixtures.csv) and model-vs-market value
* referee profiles, head-to-head, home/away splits and xG
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict

import warnings

import numpy as np
import pandas as pd

from data import NAME_FIX, RAW
from model import STATS, match_distribution, over, total_pmf

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

OUT_STATUSES = {"i", "s", "u", "n"}
ESPN_TEAMS = {"Manchester City": "Man City", "Manchester United": "Man Utd", "Tottenham Hotspur": "Spurs",
              "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
              "Brighton & Hove Albion": "Brighton", "Newcastle United": "Newcastle", "Leeds United": "Leeds",
              "West Ham United": "West Ham", "AFC Bournemouth": "Bournemouth", "Leicester City": "Leicester",
              "Sheffield United": "Sheffield Utd", "Ipswich Town": "Ipswich Town", "Coventry City": "Coventry City",
              "Hull City": "Hull City", "Sunderland": "Sunderland", "Burnley": "Burnley"}
POS_PRIOR = {  # per-90 rates used to steady players with few minutes
    "GKP": dict(g=0.0, a=0.01, sh=0.02, sot=0.01, fc=0.15, fs=0.25, yc=0.05, xg=0.0, xa=0.01),
    "DEF": dict(g=0.05, a=0.06, sh=0.6, sot=0.18, fc=0.9, fs=0.8, yc=0.17, xg=0.05, xa=0.06),
    "MID": dict(g=0.12, a=0.12, sh=1.3, sot=0.45, fc=1.0, fs=1.1, yc=0.17, xg=0.12, xa=0.12),
    "FWD": dict(g=0.33, a=0.12, sh=2.4, sot=0.95, fc=1.0, fs=1.3, yc=0.12, xg=0.33, xa=0.10),
}
SHRINK_90 = 4  # how many 90s of the position average to mix in


def r3(x):
    return round(float(x), 3)


def norm(s):
    s = unicodedata.normalize("NFD", str(s)).encode("ascii", "ignore").decode().lower()
    return [t for t in re.split(r"[^a-z]+", s) if t]


def fd_team(n):
    return NAME_FIX.get(n, n)


def espn_team(n, known):
    if n in ESPN_TEAMS:
        return ESPN_TEAMS[n]
    if n in known:
        return n
    t = norm(n)
    for k in known:
        if norm(k)[:1] == t[:1] and (set(norm(k)) & set(t)):
            return k
    return n


def poi_atleast(lam, k):
    if lam <= 0:
        return 0.0
    return 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k))


def safe(v, d=0.0):
    try:
        f = float(v)
        return d if math.isnan(f) else f
    except (TypeError, ValueError):
        return d


# ---------------------------------------------------------------- players
def load_players():
    raw = pd.read_csv(RAW / "fpl27-players_raw.csv")
    teams = pd.read_csv(RAW / "fpl27-teams.csv")
    tname = dict(zip(teams.id, teams.name))
    gw = pd.read_csv(RAW / "fpl-2026-27.csv")
    pos_of = gw.drop_duplicates("element").set_index("element").position.to_dict()
    info = {}
    for _, r in raw.iterrows():
        pid = int(r.id)
        info[pid] = {
            "id": pid, "name": str(r.web_name), "full": f"{r.first_name} {r.second_name}",
            "team": tname.get(r.team, str(r.team)), "status": r.status if isinstance(r.status, str) else "a",
            "pos": (r.get("element_type") if isinstance(r.get("element_type"), str) and r.get("element_type") else pos_of.get(pid, "MID")),
            "news": r.get("news") if isinstance(r.get("news"), str) else "",
            "chance": None if pd.isna(r.get("chance_next", float("nan"))) else int(float(r.get("chance_next"))),
        }
    return info, gw


def espn_totals(info, cur_teams):
    """Season totals per FPL player id from ESPN match stats (empty dict if none cached)."""
    try:
        import espn_soccer
        games = espn_soccer.load_games()
    except Exception:
        games = []
    if not games:
        return {}, 0
    by_team = defaultdict(list)
    for pid, p in info.items():
        by_team[p["team"]].append((pid, set(norm(p["full"])) | set(norm(p["name"])), norm(p["name"])))
    tot = defaultdict(lambda: defaultdict(float))
    matched = unmatched = 0
    cache = {}
    for g in games:
        for p in g.get("players", []):
            team = espn_team(p.get("team", ""), cur_teams)
            key = (team, p.get("name", ""))
            if key not in cache:
                toks = norm(p.get("name", ""))
                best, bs = None, 0
                for pid, ftoks, web in by_team.get(team, []):
                    if not toks:
                        continue
                    sc = len(set(toks) & ftoks) + (2 if toks[-1] in ftoks else 0) + (1 if web and web[-1] == toks[-1] else 0)
                    if sc > bs:
                        best, bs = pid, sc
                cache[key] = best if bs >= 2 else None
            pid = cache[key]
            if pid is None:
                unmatched += 1
                continue
            matched += 1
            t = tot[pid]
            t["apps"] += 1
            for k in ("g", "a", "sh", "sot", "fc", "fs", "yc", "rc"):
                t[k] += p.get(k, 0) or 0
    print(f"ESPN player stats: {len(games)} games, {matched} player rows matched, {unmatched} unmatched")
    return {k: dict(v) for k, v in tot.items()}, len(games)


def player_table(info, gw, next_gw, espn):
    gw = gw[gw.GW < next_gw]
    agg = gw.groupby("element").agg(mins=("minutes", "sum"), apps=("minutes", lambda s: int((s > 0).sum())),
                                    starts=("starts", "sum"), g=("goals_scored", "sum"), a=("assists", "sum"),
                                    xg=("expected_goals", "sum"), xa=("expected_assists", "sum"),
                                    yc=("yellow_cards", "sum"), rc=("red_cards", "sum"))
    last_gws = sorted(gw.GW.unique())[-5:]
    recent = gw[gw.GW.isin(last_gws)]
    rows = {}
    for pid, p in info.items():
        a = agg.loc[pid] if pid in agg.index else None
        rec = dict(p)
        for k in ("mins", "apps", "starts", "g", "a", "yc", "rc"):
            rec[k] = int(a[k]) if a is not None else 0
        rec["xg"] = round(float(a["xg"]), 2) if a is not None else 0.0
        rec["xa"] = round(float(a["xa"]), 2) if a is not None else 0.0
        mine = recent[recent.element == pid].set_index("GW")
        rec["form"] = [int(mine.minutes.get(g, 0)) if g in mine.index else 0 for g in last_gws]
        rec["form_starts"] = [int(mine.starts.get(g, 0)) if g in mine.index else 0 for g in last_gws]
        e = espn.get(pid)
        if e:
            for k in ("sh", "sot", "fc", "fs"):
                rec[k] = int(e.get(k, 0))
        rows[pid] = rec
    return rows, last_gws


def availability(p):
    if p["status"] in OUT_STATUSES:
        return 0.0
    if p["chance"] is not None:
        return p["chance"] / 100
    return 1.0 if p["status"] == "a" else 0.5


def predicted_xi(team_players):
    """Most likely starting XI from recent starts and availability."""
    w = [1, 2, 3, 4, 5]
    cand = []
    for p in team_players:
        fs = p["form_starts"][-5:]
        score = sum(s * wt for s, wt in zip(fs, w[-len(fs):])) + p["starts"] * 0.05 + p["mins"] / 9000
        score *= availability(p)
        if availability(p) >= 0.5:
            cand.append((score, p))
    cand.sort(key=lambda x: -x[0])
    gks = [p for s, p in cand if p["pos"] == "GKP"]
    out = [p for s, p in cand if p["pos"] != "GKP"]
    xi = gks[:1]
    need = {"DEF": 3, "MID": 2, "FWD": 1}
    chosen = []
    for pos, n in need.items():
        chosen += [p for p in out if p["pos"] == pos][:n]
    for p in out:
        if len(chosen) >= 10:
            break
        if p not in chosen and not (p["pos"] == "DEF" and sum(c["pos"] == "DEF" for c in chosen) >= 5) \
                and not (p["pos"] == "FWD" and sum(c["pos"] == "FWD" for c in chosen) >= 3):
            chosen.append(p)
    xi += sorted(chosen, key=lambda p: ["DEF", "MID", "FWD"].index(p["pos"]) if p["pos"] in ("DEF", "MID", "FWD") else 3)
    form = "-".join(str(sum(p["pos"] == k for p in xi)) for k in ("DEF", "MID", "FWD"))
    return xi, form


def exp_minutes(p, in_xi):
    played = [m for m in p["form"] if m > 0]
    avg_start = np.mean([m for m, s in zip(p["form"], p["form_starts"]) if s]) if any(p["form_starts"]) else 80
    if in_xi:
        m = min(90, max(60, avg_start))
    else:
        sub = [m for m, s in zip(p["form"], p["form_starts"]) if m > 0 and not s]
        m = min(30, np.mean(sub)) * len(sub) / max(len(p["form"]), 1) if sub else 0
        if not played:
            m = 0
    return float(m * availability(p))


def rates90(p, has_espn):
    pr = POS_PRIOR.get(p["pos"], POS_PRIOR["MID"])
    n90 = p["mins"] / 90
    r = {}
    for k in ("xg", "xa", "yc"):
        r[k] = (p[k] + pr[k] * SHRINK_90) / (n90 + SHRINK_90)
    if has_espn and "sh" in p:
        for k in ("sh", "sot", "fc", "fs"):
            r[k] = (p.get(k, 0) + pr[k] * SHRINK_90) / (n90 + SHRINK_90)
    else:  # no shot data for him: position average, nudged by how much xG the player gets
        lift = 0.4 + 0.6 * min(3.0, r["xg"] / pr["xg"]) if pr["xg"] > 0 else 1.0
        r["sh"], r["sot"] = pr["sh"] * lift, pr["sot"] * lift
        if has_espn:
            r["fc"], r["fs"] = pr["fc"], pr["fs"]
    return r


# ---------------------------------------------------------------- props + sim inputs
def fixture_players(f, players_by_team, has_espn, models):
    out = {"home": [], "away": []}
    xi = {}
    for side in ("home", "away"):
        team = f[side]
        plist = players_by_team.get(team, [])
        lineup, form = predicted_xi(plist)
        ids = {p["id"] for p in lineup}
        xi[side] = {"formation": form, "ids": [p["id"] for p in lineup],
                    "out": [{"id": p["id"], "name": p["name"], "news": p["news"] or "Unavailable", "chance": p["chance"]}
                            for p in plist if availability(p) < 0.5 and (sum(p["form_starts"]) >= 1 or p["mins"] >= 270)],
                    "doubt": [{"id": p["id"], "name": p["name"], "news": p["news"], "chance": p["chance"]}
                              for p in plist if 0.5 <= availability(p) < 1 and (sum(p["form_starts"]) >= 1 or p["mins"] >= 270)]}
        st = f["stats"]
        mu = {"g": st["goals"][f"{side}_exp"], "sh": st["shots"][f"{side}_exp"], "sot": st["sot"][f"{side}_exp"],
              "fc": st["fouls"][f"{side}_exp"], "yc": st["cards"][f"{side}_exp"]}
        opp_side = "away" if side == "home" else "home"
        mu["fs"] = st["fouls"][f"{opp_side}_exp"]
        rows = []
        for p in plist:
            em = exp_minutes(p, p["id"] in ids)
            if em < 3:
                continue
            r = rates90(p, has_espn)
            rows.append((p, em, r))
        if not rows:
            continue
        frac = {p["id"]: em / 90 for p, em, r in rows}
        # each player's share of the team's expected count = his rate x minutes, scaled to the team total
        def shares(key):
            w = {p["id"]: r[key] * frac[p["id"]] for p, em, r in rows if key in r}
            s = sum(w.values())
            return {k: v / s for k, v in w.items()} if s > 0 else {}
        sg, sa, sy = shares("xg"), shares("xa"), shares("yc")
        ssh, ssot = shares("sh"), shares("sot")
        sfc, sfs = (shares("fc"), shares("fs")) if has_espn else ({}, {})
        for p, em, r in rows:
            i = p["id"]
            lam = {"g": mu["g"] * 0.97 * sg.get(i, 0), "a": mu["g"] * 0.75 * sa.get(i, 0),
                   "yc": mu["yc"] * sy.get(i, 0)}
            if has_espn:
                lam.update(sh=mu["sh"] * ssh.get(i, 0), sot=mu["sot"] * ssot.get(i, 0),
                           fc=mu["fc"] * sfc.get(i, 0), fs=mu["fs"] * sfs.get(i, 0))
            else:
                lam.update(sh=mu["sh"] * ssh.get(i, 0), sot=mu["sot"] * ssot.get(i, 0))
            rec = {"id": i, "name": p["name"], "pos": p["pos"], "xi": i in ids, "mins": round(em),
                   "lam": {k: round(v, 4) for k, v in lam.items()},
                   "p": {"score": r3(poi_atleast(lam["g"], 1)), "score2": r3(poi_atleast(lam["g"], 2)),
                         "assist": r3(poi_atleast(lam["a"], 1)), "ga": r3(1 - math.exp(-(lam["g"] + lam["a"]))),
                         "card": r3(poi_atleast(lam["yc"], 1)),
                         "sot1": r3(poi_atleast(lam["sot"], 1)), "sot2": r3(poi_atleast(lam["sot"], 2)),
                         "shot1": r3(poi_atleast(lam["sh"], 1)), "shot2": r3(poi_atleast(lam["sh"], 2)),
                         "shot3": r3(poi_atleast(lam["sh"], 3))}}
            if has_espn:
                rec["p"].update(foul1=r3(poi_atleast(lam["fc"], 1)), foul2=r3(poi_atleast(lam["fc"], 2)),
                                fouled1=r3(poi_atleast(lam["fs"], 1)), fouled2=r3(poi_atleast(lam["fs"], 2)))
            rows_out = out[side]
            rows_out.append(rec)
        out[side].sort(key=lambda r: (-r["xi"], -r["lam"]["g"] - r["lam"]["a"]))
    return out, xi


def sim_inputs(models, home, away, ref):
    s = {}
    for stat in STATS:
        m = models[stat]
        mh = m.mu(home, away, 1, ref)
        ma = m.mu(away, home, 0, ref)
        s[stat] = [round(mh, 3), round(ma, 3), None if m.dispersion is None else round(float(m.dispersion), 2)]
    return s


# ---------------------------------------------------------------- halves
def ht_share():
    hg = fg = 0
    for code in ("2324", "2425", "2526", "2627"):
        p = RAW / f"season-{code}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p).dropna(subset=["FTHG", "HTHG"])
        hg += (d.HTHG + d.HTAG).sum()
        fg += (d.FTHG + d.FTAG).sum()
    return float(hg / fg) if fg else 0.44


def pois(mu, n=11):
    k = np.arange(n)
    return np.exp(-mu) * mu ** k / np.array([math.factorial(int(i)) for i in k])


def halves(mh, ma, share):
    h1, a1 = pois(mh * share), pois(ma * share)
    h2, a2 = pois(mh * (1 - share)), pois(ma * (1 - share))
    g1 = np.outer(h1, a1)
    t1 = total_pmf(h1, a1)
    t2 = total_pmf(h2, a2)
    hi1 = sum(t1[i] * t2[:i].sum() for i in range(len(t1)))
    hi2 = sum(t2[i] * t1[:i].sum() for i in range(len(t2)))
    return {"share": r3(share),
            "ht": {"home": r3(np.tril(g1, -1).sum()), "draw": r3(np.trace(g1)), "away": r3(np.triu(g1, 1).sum())},
            "h1_over": {"0.5": r3(over(t1, 0.5)), "1.5": r3(over(t1, 1.5))},
            "h2_over": {"0.5": r3(over(t2, 0.5)), "1.5": r3(over(t2, 1.5))},
            "highest": {"first": r3(hi1), "second": r3(hi2), "tie": r3(1 - hi1 - hi2)},
            "exp": [round(mh * share, 2), round(ma * share, 2), round(mh * (1 - share), 2), round(ma * (1 - share), 2)]}


# ---------------------------------------------------------------- odds + value
def load_odds():
    p = RAW / "fd-fixtures.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p, encoding="utf-8-sig")
    d = d[d.Div == "E0"] if "Div" in d.columns else d
    out = {}
    for _, r in d.iterrows():
        key = (fd_team(r.HomeTeam), fd_team(r.AwayTeam))
        g = lambda c: (safe(r[c], None) if c in d.columns else None)
        out[key] = {
            "ref": r.Referee if "Referee" in d.columns and isinstance(r.Referee, str) else None,
            "b365": {"H": g("B365H"), "D": g("B365D"), "A": g("B365A"), "O25": g("B365>2.5"), "U25": g("B365<2.5"),
                     "AHH": g("B365AHH"), "AHA": g("B365AHA")},
            "best": {"H": g("MaxH"), "D": g("MaxD"), "A": g("MaxA"), "O25": g("Max>2.5"), "U25": g("Max<2.5"),
                     "AHH": g("MaxAHH"), "AHA": g("MaxAHA")},
            "avg": {"H": g("AvgH"), "D": g("AvgD"), "A": g("AvgA"), "O25": g("Avg>2.5"), "U25": g("Avg<2.5"),
                    "AHH": g("AvgAHH"), "AHA": g("AvgAHA")},
            "ah": g("AHh"),
        }
    return out


def goal_grid(models, home, away):
    _, _, ph, pa = match_distribution(models["goals"], home, away)
    g = np.outer(ph[:11], pa[:11])
    return g / g.sum()


def ah_ev(grid, line, odds, home=True):
    """Expected return per 1 staked on an Asian handicap (quarter lines split the stake)."""
    if odds is None or line is None:
        return None
    lines = [line] if abs(line * 2 - round(line * 2)) < 1e-9 else [line - 0.25, line + 0.25]
    ev = 0.0
    n = grid.shape[0]
    for L in lines:
        e = 0.0
        for i in range(n):
            for j in range(n):
                diff = (i - j if home else j - i) + L
                ret = odds if diff > 0 else (1 if abs(diff) < 1e-9 else 0)
                e += grid[i, j] * ret
        ev += e / len(lines)
    return ev - 1


def demargin(odds):
    inv = [1 / o for o in odds if o]
    if len(inv) != len(odds) or not inv:
        return None
    s = sum(inv)
    return [x / s for x in inv]


def value_block(f, odds, grid):
    g = f["goals"]
    model = {"H": g["home_win"], "D": g["draw"], "A": g["away_win"], "O25": g["over_2_5"], "U25": 1 - g["over_2_5"]}
    mkt = {}
    avg = odds["avg"]
    if all(avg.get(k) for k in "HDA"):
        mkt.update(zip("HDA", demargin([avg["H"], avg["D"], avg["A"]])))
    if avg.get("O25") and avg.get("U25"):
        mkt.update(zip(("O25", "U25"), demargin([avg["O25"], avg["U25"]])))
    rows = []
    names = {"H": f"{f['home']} to win", "D": "Draw", "A": f"{f['away']} to win", "O25": "Over 2.5 goals", "U25": "Under 2.5 goals"}
    for k, label in names.items():
        best = odds["best"].get(k) or odds["b365"].get(k)
        if not best or k not in mkt:
            continue
        blend = 0.5 * model[k] + 0.5 * mkt[k]  # the market knows things the model doesn't: meet it halfway
        rows.append({"key": k, "label": label, "model": r3(model[k]), "market": r3(mkt[k]), "p": r3(blend),
                     "odds": best, "b365": odds["b365"].get(k), "edge": r3(blend * best - 1)})
    line = odds.get("ah")
    if line is not None:
        for home, k in ((True, "AHH"), (False, "AHA")):
            o = odds["best"].get(k) or odds["b365"].get(k)
            if not o:
                continue
            ev = ah_ev(grid, line if home else -line, o, home)
            if ev is None:
                continue
            L = line if home else -line
            team = f["home"] if home else f["away"]
            mev = ev * 0.5 + (o / (odds["avg"].get(k) or o) - 1) * 0.5  # meet the market halfway, as above
            rows.append({"key": k, "label": f"{team} {L:+g} (Asian handicap)", "model": None, "market": None, "p": None,
                         "odds": o, "b365": odds["b365"].get(k), "edge": r3(mev)})
    return rows


# ---------------------------------------------------------------- refs, h2h, splits, xG
def season_frames():
    frames = []
    for code in ("2425", "2526", "2627"):
        p = RAW / f"season-{code}.csv"
        if p.exists():
            d = pd.read_csv(p, encoding="utf-8-sig").dropna(subset=["FTHG"])
            frames.append(d.assign(season=code))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def ref_profiles(fd):
    if fd.empty or "Referee" not in fd:
        return {}, {}
    d = fd.dropna(subset=["Referee"]).copy()
    d["cards"] = d.HY + d.AY + d.HR + d.AR
    d["fouls"] = d.HF + d.AF
    lg = {"cards": r3(d.cards.mean()), "fouls": r3(d.fouls.mean()), "home_cards": r3((d.HY + d.HR).mean()),
          "away_cards": r3((d.AY + d.AR).mean())}
    out = {}
    for ref, g in d.groupby("Referee"):
        cur = g[g.season == "2627"]
        out[ref] = {"games": int(len(g)), "games_now": int(len(cur)), "cards": r3(g.cards.mean()),
                    "cards_now": r3(cur.cards.mean()) if len(cur) else None, "fouls": r3(g.fouls.mean()),
                    "home_cards": r3((g.HY + g.HR).mean()), "away_cards": r3((g.AY + g.AR).mean()),
                    "reds": int((g.HR + g.AR).sum()), "over35": r3((g.cards > 3.5).mean())}
    return out, lg


def h2h(allm, home, away, n=6):
    m = allm[((allm.home == home) & (allm.away == away)) | ((allm.home == away) & (allm.away == home))]
    m = m.dropna(subset=["hg"]).sort_values("date").tail(n)
    num = lambda v: None if pd.isna(v) else int(v)
    return [{"date": d.date.strftime("%Y-%m-%d"), "home": d.home, "away": d.away, "hg": num(d.hg), "ag": num(d.ag),
             "hc": num(d.hc), "ac": num(d.ac), "hk": num(d.hcards), "ak": num(d.acards)} for d in m.itertuples()][::-1]


def splits(fd, team):
    d = fd[fd.season == "2627"] if not fd.empty else fd
    out = {}
    for where, col, opp in (("home", "Home", "Away"), ("away", "Away", "Home")):
        g = d[d[f"{col}Team"].map(fd_team) == team] if not d.empty else d
        if g.empty:
            continue
        h, a = col[0], opp[0]
        out[where] = {"p": int(len(g)),
                      "w": int((g[f"FT{h}G"] > g[f"FT{a}G"]).sum()), "d": int((g.FTHG == g.FTAG).sum()),
                      "l": int((g[f"FT{h}G"] < g[f"FT{a}G"]).sum()),
                      "gf": r3(g[f"FT{h}G"].mean()), "ga": r3(g[f"FT{a}G"].mean()),
                      "cf": r3(g[f"{h}C"].mean()), "ca": r3(g[f"{a}C"].mean()),
                      "kf": r3((g[f"{h}Y"] + g[f"{h}R"]).mean()), "ka": r3((g[f"{a}Y"] + g[f"{a}R"]).mean()),
                      "sf": r3(g[f"{h}S"].mean()), "sa": r3(g[f"{a}S"].mean()),
                      "o25": r3(((g.FTHG + g.FTAG) > 2.5).mean()), "btts": r3(((g.FTHG > 0) & (g.FTAG > 0)).mean())}
        if f"{h}xG" in g:
                out[where].update(xgf=r3(g[f"{h}xG"].mean()), xga=r3(g[f"{a}xG"].mean()))
    return out


def xg_table(fd):
    if fd.empty or "HxG" not in fd:
        return {}
    d = fd[fd.season == "2627"].dropna(subset=["HxG"]).copy()
    d["date"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
    d = d.sort_values("date")
    out = {}
    teams = set(d.HomeTeam.map(fd_team)) | set(d.AwayTeam.map(fd_team))
    for t in teams:
        rows = []
        for r in d.itertuples():
            if fd_team(r.HomeTeam) == t:
                rows.append((r.HxG, r.AxG, r.FTHG, r.FTAG))
            elif fd_team(r.AwayTeam) == t:
                rows.append((r.AxG, r.HxG, r.FTAG, r.FTHG))
        if not rows:
            continue
        a = np.array(rows, dtype=float)
        out[t] = {"p": len(rows), "xgf": r3(a[:, 0].mean()), "xga": r3(a[:, 1].mean()), "gf": r3(a[:, 2].mean()),
                  "ga": r3(a[:, 3].mean()), "last5": [[round(x, 2), round(y, 2)] for x, y, _, _ in rows[-5:]]}
    return out


# ---------------------------------------------------------------- main entry
def build(data, models, allm, next_gw):
    info, gw = load_players()
    cur_teams = set(data["teams"].keys())
    espn, n_espn = espn_totals(info, cur_teams)
    has_espn = n_espn >= 10
    players, last_gws = player_table(info, gw, next_gw, espn)
    by_team = defaultdict(list)
    for p in players.values():
        by_team[p["team"]].append(p)

    odds = load_odds()
    fd = season_frames()
    refs, ref_lg = ref_profiles(fd)
    share = ht_share()
    n_val = 0
    for f in data["fixtures"]:
        o = odds.get((f["home"], f["away"]))
        ref = o["ref"] if o and o.get("ref") else None
        if ref and ref in models["cards"].refs:  # referee known: redo cards/fouls with his effect
            for stat in ("cards", "fouls"):
                mh, ma, ph, pa = match_distribution(models[stat], f["home"], f["away"], ref)
                tot = total_pmf(ph, pa)
                s = f["stats"][stat]
                s["home_exp"], s["away_exp"] = round(mh, 2), round(ma, 2)
                s["total_lines"] = [{"line": x["line"], "over": r3(over(tot, x["line"]))} for x in s["total_lines"]]
                s["home_lines"] = [{"line": x["line"], "over": r3(over(ph, x["line"]))} for x in s["home_lines"]]
                s["away_lines"] = [{"line": x["line"], "over": r3(over(pa, x["line"]))} for x in s["away_lines"]]
        f["ref"] = ref
        f["sim"] = sim_inputs(models, f["home"], f["away"], ref)
        f["halves"] = halves(f["stats"]["goals"]["home_exp"], f["stats"]["goals"]["away_exp"], share)
        f["props"], f["xi"] = fixture_players(f, by_team, has_espn, models)
        f["h2h"] = h2h(allm, f["home"], f["away"])
        f["splits"] = {"home": splits(fd, f["home"]), "away": splits(fd, f["away"])}
        if o:
            f["odds"] = {k: o[k] for k in ("b365", "best", "avg", "ah")}
            f["value"] = value_block(f, o, goal_grid(models, f["home"], f["away"]))
            n_val += 1
    keep = ("id", "name", "full", "pos", "status", "news", "chance", "mins", "apps", "starts", "g", "a", "xg", "xa",
            "yc", "rc", "sh", "sot", "fc", "fs", "form", "form_starts")
    data["squads"] = {t: sorted([{k: p[k] for k in keep if k in p} for p in ps if p["mins"] > 0 or p["news"]],
                                key=lambda p: (["GKP", "DEF", "MID", "FWD"].index(p["pos"]) if p["pos"] in ("GKP", "DEF", "MID", "FWD") else 4, -p["mins"]))
                      for t, ps in by_team.items() if t in cur_teams}
    data["squad_gws"] = [int(g) for g in last_gws]
    data["refs"] = refs
    data["ref_league"] = ref_lg
    data["xg"] = xg_table(fd)
    data["player_stats_source"] = "espn" if has_espn else "fpl_estimate"
    n_prices = attach_prices(data, fd)
    try:
        data["value_check"] = value_check(allm, fd)
    except Exception as e:
        print(f"value check failed: {e}")
    print(f"extras: {len(data['squads'])} squads, odds for {n_val} fixtures, {len(refs)} referees, "
          f"player shots/fouls from {'ESPN' if has_espn else 'FPL xG estimate (no ESPN data yet)'}")
    return data


# ---------------------------------------------------------------- prices and "beat the close"
def _fair(prices):
    """Bookmaker prices -> fair chances (margin taken out), or None."""
    try:
        inv = [1 / float(p) for p in prices]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if any(math.isnan(x) for x in inv):
        return None
    s = sum(inv)
    return [x / s for x in inv]


def match_prices(r):
    """Early (pre-match) and closing prices for one Football-Data row."""
    g = lambda c: safe(r.get(c), None)
    out = {}
    for tag, pre in (("early", ""), ("close", "C")):
        avg = [g(f"Avg{pre}H"), g(f"Avg{pre}D"), g(f"Avg{pre}A")]
        ou = [g(f"Avg{pre}>2.5"), g(f"Avg{pre}<2.5")]
        exch = [g(f"BFE{pre}H"), g(f"BFE{pre}D"), g(f"BFE{pre}A")]
        exou = [g(f"BFE{pre}>2.5"), g(f"BFE{pre}<2.5")]
        fr = _fair(exch) if all(exch) else _fair(avg) if all(avg) else None
        fo = _fair(exou) if all(exou) else _fair(ou) if all(ou) else None
        out[tag] = {"H": g(f"B365{pre}H"), "D": g(f"B365{pre}D"), "A": g(f"B365{pre}A"),
                    "O25": g(f"B365{pre}>2.5"), "U25": g(f"B365{pre}<2.5"),
                    "best": {"H": g(f"Max{pre}H"), "D": g(f"Max{pre}D"), "A": g(f"Max{pre}A"),
                             "O25": g(f"Max{pre}>2.5"), "U25": g(f"Max{pre}<2.5")},
                    "fair": None if not (fr and fo) else {"H": r3(fr[0]), "D": r3(fr[1]), "A": r3(fr[2]),
                                                          "O25": r3(fo[0]), "U25": r3(fo[1])}}
    return out


def attach_prices(data, fd):
    """Early and closing prices on every finished match of the season (used for 'beat the close')."""
    if fd.empty:
        return 0
    cur = fd[fd.season == "2627"]
    by = {(fd_team(r["HomeTeam"]), fd_team(r["AwayTeam"])): r for r in cur.to_dict("records")}
    n = 0
    for f in data.get("season_fixtures", []):
        r = by.get((f["home"], f["away"]))
        if r is not None:
            f["prices"] = match_prices(r)
            n += 1
    return n


def value_check(allm, fd, edges=(0.02, 0.05, 0.10)):
    """How the value finder would have done this season: walk forward month by month, find the
    same edges the app shows (model blended half-and-half with the market), 'bet' at the best early
    price and compare with the result and with the closing price."""
    from model import StatModel
    if fd.empty:
        return None
    cur = fd[fd.season == "2627"].copy()
    cur["date"] = pd.to_datetime(cur.Date, dayfirst=True, format="mixed")
    cur = cur.dropna(subset=["FTHG"]).sort_values("date")
    if len(cur) < 30:
        return None
    rows = []
    for start in pd.date_range(cur.date.min().replace(day=1), cur.date.max(), freq="MS"):
        block = cur[(cur.date >= start) & (cur.date < start + pd.offsets.MonthBegin(1))]
        if block.empty:
            continue
        m = StatModel("goals").fit(allm, start)
        for r in block.to_dict("records"):
            h, a = fd_team(r["HomeTeam"]), fd_team(r["AwayTeam"])
            _, _, ph, pa = match_distribution(m, h, a)
            grid = np.outer(ph[:11], pa[:11]); grid /= grid.sum()
            model = {"H": np.tril(grid, -1).sum(), "D": np.trace(grid), "A": np.triu(grid, 1).sum()}
            model["O25"] = sum(grid[i, j] for i in range(11) for j in range(11) if i + j > 2)
            model["U25"] = 1 - model["O25"]
            pr = match_prices(r)
            mk_early = _fair([safe(r.get(c), None) for c in ("AvgH", "AvgD", "AvgA")])
            mk_ou = _fair([safe(r.get("Avg>2.5"), None), safe(r.get("Avg<2.5"), None)])
            close = pr["close"]["fair"]
            if not (mk_early and mk_ou and close):
                continue
            market = {"H": mk_early[0], "D": mk_early[1], "A": mk_early[2], "O25": mk_ou[0], "U25": mk_ou[1]}
            res = "H" if r["FTHG"] > r["FTAG"] else "D" if r["FTHG"] == r["FTAG"] else "A"
            won = {"H": res == "H", "D": res == "D", "A": res == "A",
                   "O25": r["FTHG"] + r["FTAG"] > 2.5, "U25": r["FTHG"] + r["FTAG"] < 2.5}
            for k in model:
                price = pr["early"]["best"][k] or pr["early"][k]
                if not price:
                    continue
                p = 0.5 * model[k] + 0.5 * market[k]
                rows.append({"k": k, "edge": p * price - 1, "price": price, "won": bool(won[k]),
                             "clv": price * close[k] - 1, "model": model[k], "close": close[k], "y": bool(won[k])})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    out = {"season": "2026/27", "matches": int(len(df) // 5), "edges": []}
    for e in edges:
        b = df[df.edge >= e]
        if not len(b):
            out["edges"].append({"min": e, "bets": 0})
            continue
        profit = (b.won * b.price - 1).sum()
        out["edges"].append({"min": e, "bets": int(len(b)), "won": int(b.won.sum()), "profit": r3(profit),
                             "roi": r3(profit / len(b)), "clv": r3(b.clv.mean()), "beat_close": r3((b.clv > 0).mean())})
    # is the model closer to the truth than the closing price? (log loss, lower is better)
    res = df[df.k.isin(["H", "D", "A"])]
    hit = res[res.y]
    out["log_loss"] = {"model": r3(-np.log(hit.model).mean()), "closing_market": r3(-np.log(hit.close).mean())}
    return out
