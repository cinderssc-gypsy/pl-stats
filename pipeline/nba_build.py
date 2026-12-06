"""Build app/nba.json: upcoming games, player prop projections, standings, team stats,
recent results (for settling bets) and a walk-forward accuracy check.

Player model, per stat (points, rebounds, assists, 3-pointers, steals, blocks):
  expected = per-minute rate (recent games count more, shrunk to the position average)
           x projected minutes (recent minutes, cut for injury status)
           x opponent factor (how much the opponent allows vs the league, half-weight)
Chances of going over a line come from a negative binomial whose spread is fitted
to how far real results land from the projections.
"""
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
NBA = ROOT / "data" / "nba"
OUT = ROOT / "app" / "nba.json"
STATS = ["pts", "reb", "ast", "tpm", "stl", "blk"]
COMBOS = {"pra": ["pts", "reb", "ast"], "pr": ["pts", "reb"], "pa": ["pts", "ast"], "ra": ["reb", "ast"]}
ALL = STATS + list(COMBOS)
LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "tpm": "3-pointers", "stl": "Steals", "blk": "Blocks",
         "pra": "Pts + Reb + Ast", "pr": "Pts + Reb", "pa": "Pts + Ast", "ra": "Reb + Ast"}
STEP = {"pts": 2, "reb": 1, "ast": 1, "tpm": 1, "stl": 1, "blk": 1, "pra": 3, "pr": 2, "pa": 2, "ra": 2}
OPP_ADJ = {"pts", "reb", "ast", "tpm"}
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NY", "ORL", "PHI", "TOR", "WSH"}
INJ_MULT = {"out": 0.0, "doubtful": 0.25, "questionable": 0.8, "day-to-day": 0.9, "probable": 0.95}
HALF_LIFE_GAMES = 8
PRIOR_MIN = 60          # minutes of position-average play mixed into every rate
DEFAULT_K = {"pts": 12, "reb": 8, "ast": 6, "tpm": 3, "stl": 4, "blk": 2.5, "pra": 18, "pr": 15, "pa": 14, "ra": 9}


def pos_group(p):
    p = (p or "F").upper()
    return "C" if p.startswith("C") else "G" if "G" in p else "F"


def load():
    games = []
    for f in sorted((NBA / "games").glob("*.json")):
        g = json.loads(f.read_text())
        g["dt"] = datetime.fromisoformat(g["date"].replace("Z", "+00:00"))
        games.append(g)
    games.sort(key=lambda g: g["dt"])
    sched = []
    for f in sorted((NBA / "days").glob("*.json")):
        for g in json.loads(f.read_text()):
            g["dt"] = datetime.fromisoformat(g["date"].replace("Z", "+00:00"))
            sched.append(g)
    sched = list({g["id"]: g for g in sched}.values())
    sched.sort(key=lambda g: g["dt"])
    inj = json.loads((NBA / "injuries.json").read_text()) if (NBA / "injuries.json").exists() else {}
    return games, sched, inj


class League:
    """Everything known before a given time."""
    def __init__(self, games):
        self.games = games
        self.logs = defaultdict(list)       # pid -> [row]
        self.info = {}
        self.team_games = defaultdict(list)  # team -> [(dt, id)]
        self.allowed = defaultdict(lambda: defaultdict(list))  # team -> stat -> [opp total per game]
        for g in games:
            h, a = g["home"]["abbr"], g["away"]["abbr"]
            tot = {h: defaultdict(float), a: defaultdict(float)}
            for p in g["players"]:
                if p["team"] not in tot:
                    continue
                opp = a if p["team"] == h else h
                row = {"dt": g["dt"], "gid": g["id"], "opp": opp, "home": p["team"] == h, "dnp": p["dnp"], "min": p["min"],
                       **{s: p.get(s, 0) or 0 for s in STATS}}
                self.logs[p["id"]].append(row)
                self.info[p["id"]] = {"name": p["name"], "short": p.get("short"), "team": p["team"], "pos": p.get("pos")}
                for s in STATS:
                    tot[p["team"]][s] += row[s]
            self.team_games[h].append((g["dt"], g["id"]))
            self.team_games[a].append((g["dt"], g["id"]))
            for team, opp in ((h, a), (a, h)):
                for s in STATS:
                    self.allowed[opp][s].append((g["dt"], tot[team][s]))

    def pos_rates(self, before):
        num, den = defaultdict(lambda: defaultdict(float)), defaultdict(float)
        for pid, rows in self.logs.items():
            pg = pos_group(self.info[pid]["pos"])
            for r in rows:
                if r["dt"] < before and not r["dnp"] and r["min"] > 0:
                    den[pg] += r["min"]
                    for s in STATS:
                        num[pg][s] += r[s]
        return {pg: {s: num[pg][s] / den[pg] for s in STATS} for pg in den}

    def opp_factor(self, before):
        league = {s: np.mean([v for t in self.allowed for d, v in self.allowed[t][s] if d < before] or [1]) for s in STATS}
        fac = {}
        for t in self.allowed:
            fac[t] = {}
            for s in STATS:
                vals = [v for d, v in self.allowed[t][s] if d < before][-20:]
                n = len(vals)
                ratio = (sum(vals) + league[s] * 5) / ((n + 5) * league[s]) if league[s] else 1
                fac[t][s] = 1 + 0.5 * (ratio - 1) if s in OPP_ADJ else 1.0
        return fac

    def project(self, pid, before, opp, pos_rates, opp_fac, inj_status=None):
        rows = [r for r in self.logs[pid] if r["dt"] < before]
        played = [r for r in rows if not r["dnp"] and r["min"] > 0]
        if len(played) < 2:
            return None
        team = self.info[pid]["team"]
        recent = played[-25:][::-1]
        w = np.array([0.5 ** (k / HALF_LIFE_GAMES) for k in range(len(recent))])
        mins = np.array([r["min"] for r in recent])
        prior = pos_rates.get(pos_group(self.info[pid]["pos"]), {})
        rate = {s: (float((w * np.array([r[s] for r in recent])).sum()) + prior.get(s, 0) * PRIOR_MIN) / (float((w * mins).sum()) + PRIOR_MIN) for s in STATS}
        last5 = played[-5:][::-1]
        wm = np.array([0.5 ** (k / 2) for k in range(len(last5))])
        proj_min = float((wm * np.array([r["min"] for r in last5])).sum() / wm.sum())
        # sat out the team's last two games for non-injury reasons -> rotation risk
        tg = [gid for d, gid in self.team_games[team] if d < before][-2:]
        missed = sum(1 for r in rows if r["gid"] in tg and r["dnp"])
        if missed == 2:
            proj_min *= 0.5
        mult = 1.0
        if inj_status:
            mult = INJ_MULT.get(inj_status.lower(), 1.0)
        proj_min *= mult
        mu = {s: rate[s] * proj_min * opp_fac.get(opp, {}).get(s, 1.0) for s in STATS}
        for c, parts in COMBOS.items():
            mu[c] = sum(mu[p] for p in parts)
        return {"min": proj_min, "mu": mu, "n": len(played)}


def nb_over(mu, k, line):
    """P(X > line) for a negative binomial with mean mu, size k."""
    if mu <= 0:
        return 0.0
    p = k / (k + mu)
    return float(sps.nbinom.sf(math.floor(line), k, p))


def lines_for(stat, mu):
    base = math.floor(mu) + 0.5 if mu - math.floor(mu) >= 0.5 else max(0.5, math.floor(mu) - 0.5)
    st = STEP[stat]
    out = sorted({max(0.5, base - st), base, base + st})
    return out


def team_ratings(games, before):
    pf, pa = defaultdict(list), defaultdict(list)
    for g in games:
        if g["dt"] >= before or g["hs"] is None:
            continue
        for t, f, a in ((g["home"]["abbr"], g["hs"], g["as"]), (g["away"]["abbr"], g["as"], g["hs"])):
            pf[t].append(f); pa[t].append(a)
    lg = np.mean([x for v in pf.values() for x in v]) if pf else 112
    rat = {}
    for t in set(pf) | set(pa):
        n = len(pf[t])
        rat[t] = ((sum(pf[t][-20:]) + lg * 3) / (min(n, 20) + 3), (sum(pa[t][-20:]) + lg * 3) / (min(n, 20) + 3))
    return rat, lg


def game_pred(rat, lg, h, a):
    ho, hd = rat.get(h, (lg, lg)); ao, ad = rat.get(a, (lg, lg))
    eh = (ho + ad) / 2 + 1.5
    ea = (ao + hd) / 2 - 1.5
    p_home = float(sps.norm.sf(0, loc=eh - ea, scale=12.5))
    return eh, ea, p_home


SHRINK = {}  # per stat: how far to trust the raw chances (fitted in the backtest)


def chance(stat, mu, line):
    p = nb_over(mu, K_FIT.get(stat, DEFAULT_K[stat]), line)
    return 0.5 + SHRINK.get(stat, 1.0) * (p - 0.5)


K_FIT = {}


def backtest(league, games):
    """Walk forward through the season: project each game from earlier games only."""
    if not games:
        return None, DEFAULT_K
    start = games[0]["dt"] + timedelta(days=21)
    days = sorted({g["dt"].date() for g in games if g["dt"] >= start})
    rec = []
    for day in days:
        before = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=6)
        pr, of = league.pos_rates(before), league.opp_factor(before)
        for g in [g for g in games if g["dt"].date() == day]:
            for p in g["players"]:
                if p["dnp"] or p["min"] <= 0:
                    continue
                opp = g["away"]["abbr"] if p["team"] == g["home"]["abbr"] else g["home"]["abbr"]
                pj = league.project(p["id"], before, opp, pr, of)
                if not pj or pj["n"] < 5:
                    continue
                prev = [r for r in league.logs[p["id"]] if r["dt"] < before and not r["dnp"] and r["min"] > 0]
                actual = {s: p.get(s, 0) or 0 for s in STATS}
                for c, parts in COMBOS.items():
                    actual[c] = sum(actual[x] for x in parts)
                for s in ALL:
                    seq = [sum(r[x] for x in COMBOS[s]) if s in COMBOS else r[s] for r in prev]
                    rec.append((s, pj["mu"][s], actual[s], float(np.mean(seq)), float(np.mean(seq[-10:]))))
    if not rec:
        return None, DEFAULT_K
    k = {}
    summary = {"games_from": str(days[0]) if days else None, "player_games": len(rec) // len(ALL), "stats": []}
    for s in ALL:
        r = [x for x in rec if x[0] == s]
        mu = np.array([x[1] for x in r]); y = np.array([x[2] for x in r])
        base = np.array([x[3] for x in r]); l10 = np.array([x[4] for x in r])
        excess = (((y - mu) ** 2 - mu).mean()) / max((mu ** 2).mean(), 1e-9)
        k[s] = float(np.clip(1 / excess, 0.8, 200)) if excess > 0 else 200.0
        # proxy bookmaker line: last-10 average rounded to the nearest .5 below/above
        line = np.floor(l10) + 0.5
        p_raw = np.array([nb_over(m, k[s], L) for m, L in zip(mu, line)])
        hit = y > line
        # how much of the model's confidence held up: shrink chances toward 50% by this factor
        x = p_raw - 0.5
        a = float(np.clip((x * (hit - 0.5)).sum() / max((x * x).sum(), 1e-9), 0.2, 1.0))
        SHRINK[s] = a
        p_over = 0.5 + a * x
        bins = [0, .35, .45, .55, .65, 1.01]
        cal = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p_over >= lo) & (p_over < hi)
            if m.sum() >= 20:
                cal.append({"range": f"{int(lo*100)}-{min(100,int(hi*100))}%", "n": int(m.sum()),
                            "predicted": round(float(p_over[m].mean()), 3), "actual": round(float(hit[m].mean()), 3)})
        brier = float(((p_over - hit) ** 2).mean()); brier0 = float(((hit.mean() - hit) ** 2).mean())
        strong = (p_over >= 0.6) | (p_over <= 0.4)
        summary["stats"].append({
            "stat": s, "label": LABEL[s], "n": int(len(r)),
            "mae_model": round(float(np.abs(y - mu).mean()), 2), "mae_season_avg": round(float(np.abs(y - base).mean()), 2),
            "brier_skill_pct": round(100 * (1 - brier / brier0), 1) if brier0 else 0.0,
            "strong_n": int(strong.sum()), "trust": round(a, 2),
            "strong_hit": round(float(((p_over >= 0.6) & hit | (p_over <= 0.4) & ~hit)[strong].mean()), 3) if strong.sum() else None,
            "calibration": cal,
        })
    return summary, k


def main():
    if not (NBA / "days").exists():
        print("NBA: no data yet - skipping")
        return
    games, sched, inj = load()
    league = League(games)
    summary, K = backtest(league, games)
    K_FIT.update(K)
    now = datetime.now(timezone.utc)
    pr, of = league.pos_rates(now), league.opp_factor(now)
    rat, lg = team_ratings(sched, now)
    # upcoming: games that haven't finished, from 6h ago to 3 days ahead
    upcoming = [g for g in sched if not g["done"] and now - timedelta(hours=6) <= g["dt"] <= now + timedelta(days=3)]
    players, fixtures = {}, []
    roster = defaultdict(set)
    for pid, i in league.info.items():
        roster[i["team"]].add(pid)
    for g in upcoming:
        h, a = g["home"]["abbr"], g["away"]["abbr"]
        eh, ea, ph = game_pred(rat, lg, h, a)
        fx = {"id": g["id"], "date": g["date"], "home": g["home"], "away": g["away"], "pHome": round(ph, 3),
              "expHome": round(eh, 1), "expAway": round(ea, 1), "total": round(eh + ea, 1),
              "pOver": {str(L): round(float(sps.norm.sf(L, eh + ea, 17)), 3) for L in [math.floor(eh + ea) - 5.5, math.floor(eh + ea) + 0.5, math.floor(eh + ea) + 5.5]},
              "players": {"home": [], "away": []}}
        for side, team, opp in (("home", h, a), ("away", a, h)):
            for pid in roster[team]:
                st = (inj.get(league.info[pid]["name"]) or {}).get("status")
                pj = league.project(pid, now, opp, pr, of, st)
                if not pj or pj["min"] < 1 and not st:
                    continue
                players.setdefault(pid, {})["proj"] = {
                    "game": g["id"], "opp": opp, "min": round(pj["min"], 1),
                    "stats": {s: {"mu": round(pj["mu"][s], 1), "lines": [{"l": L, "p": round(chance(s, pj["mu"][s], L), 3)} for L in lines_for(s, pj["mu"][s])]} for s in ALL}}
                fx["players"][side].append(pid)
            fx["players"][side].sort(key=lambda p: -players[p]["proj"]["stats"]["pts"]["mu"])
        fixtures.append(fx)
    # season numbers and last-10 logs for every player who has played
    cut = now - timedelta(days=150)
    for pid, rows in league.logs.items():
        played = [r for r in rows if not r["dnp"] and r["min"] > 0]
        if not played or rows[-1]["dt"] < cut:
            continue
        i = league.info[pid]
        rec = players.setdefault(pid, {})
        rec.update({"name": i["name"], "short": i["short"], "team": i["team"], "pos": i["pos"], "gp": len(played),
                    "mpg": round(float(np.mean([r["min"] for r in played])), 1),
                    "avg": {s: round(float(np.mean([r[s] for r in played])), 1) for s in STATS},
                    "l10": [[r["dt"].strftime("%Y-%m-%d"), r["opp"], int(r["min"])] + [int(r[s]) for s in STATS] for r in played[-10:][::-1]]})
        if i["name"] in inj:
            rec["inj"] = inj[i["name"]]
    players = {p: v for p, v in players.items() if "name" in v}
    # standings + team stats
    teams = {}
    for g in sched:
        for side in ("home", "away"):
            t = g[side]
            teams.setdefault(t["abbr"], {"name": t["name"], "short": t["short"], "conf": "East" if t["abbr"] in EAST else "West",
                                         "w": 0, "l": 0, "pf": [], "pa": [], "form": []})
        if g["done"] and g["hs"] is not None:
            for t, f, a in ((g["home"]["abbr"], g["hs"], g["as"]), (g["away"]["abbr"], g["as"], g["hs"])):
                T = teams[t]; T["pf"].append(f); T["pa"].append(a)
                T["w" if f > a else "l"] += 1; T["form"].append("W" if f > a else "L")
    team_out = {}
    for t, T in teams.items():
        n = len(T["pf"])
        tot = defaultdict(float)
        for g in games:
            for p in g["players"]:
                if p["team"] == t:
                    for s in STATS:
                        tot[s] += p.get(s, 0) or 0
        ng = sum(1 for g in games if t in (g["home"]["abbr"], g["away"]["abbr"])) or 1
        team_out[t] = {"name": T["name"], "short": T["short"], "conf": T["conf"], "w": T["w"], "l": T["l"],
                       "ppg": round(np.mean(T["pf"]), 1) if n else None, "oppg": round(np.mean(T["pa"]), 1) if n else None,
                       "rpg": round(tot["reb"] / ng, 1), "apg": round(tot["ast"] / ng, 1), "tpg": round(tot["tpm"] / ng, 1),
                       "form": T["form"][-10:][::-1]}
    # results from the last 30 days (enough to settle recent bets; settled bets keep their result)
    res_cut = now - timedelta(days=30)
    results = {}
    for g in games:
        if g["dt"] < res_cut:
            continue
        results[g["id"]] = {"date": g["date"], "home": g["home"]["abbr"], "away": g["away"]["abbr"], "hs": g["hs"], "as": g["as"],
                            "p": {p["id"]: ([0] * 7 if p["dnp"] else [int(p["min"])] + [int(p.get(s, 0) or 0) for s in STATS]) for p in g["players"]},
                            "dnp": [p["id"] for p in g["players"] if p["dnp"]]}
    # the full calendar (for picking a game when adding a bet)
    cal = [{"id": g["id"], "date": g["date"], "home": g["home"]["abbr"], "away": g["away"]["abbr"], "done": g["done"]}
           for g in sched if now - timedelta(days=45) <= g["dt"] <= now + timedelta(days=10)]
    out = {"generated": now.isoformat(timespec="minutes"), "season": "2026/27", "labels": LABEL, "steps": STEP,
           "fixtures": fixtures, "players": players, "teams": team_out, "results": results, "calendar": cal, "shrink": {k: round(float(v), 3) for k, v in SHRINK.items()},
           "accuracy": summary, "k": {s: round(v, 2) for s, v in K.items()}}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"NBA: wrote {OUT.name} ({OUT.stat().st_size // 1024} KB), {len(fixtures)} upcoming games, {len(players)} players")


if __name__ == "__main__":
    main()
