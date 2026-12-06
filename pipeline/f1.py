"""Formula 1: results from the free Jolpica API (the Ergast replacement), a driver rating fitted to recent
race and qualifying orders, and a simulation of the next race.

Writes app/f1.json.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from scipy.optimize import minimize

BASE = "https://api.jolpi.ca/ergast/f1"
ROOT = Path(__file__).resolve().parent.parent / "data" / "f1"
OUT = Path(__file__).resolve().parent.parent / "app" / "f1.json"
UA = {"User-Agent": "pl-stats personal app"}
HALF_LIFE = 8          # races: older races count half as much after this many
N_SIM = 20000
FINISHED = ("Finished",)


def _get(path):
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/{path}", headers=UA, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(5 + 5 * attempt)
        except Exception:
            time.sleep(2)
    return None


def _paged(path):
    races, offset = {}, 0
    while True:
        j = _get(f"{path}.json?limit=100&offset={offset}")
        if not j:
            return None if not races else list(races.values())
        mr = j["MRData"]
        for r in mr["RaceTable"]["Races"]:
            k = r["round"]
            if k in races:   # results for one race can span pages
                for key in ("Results", "QualifyingResults", "SprintResults"):
                    if key in r:
                        races[k].setdefault(key, []).extend(r[key])
            else:
                races[k] = r
        offset += int(mr.get("limit", 100))
        if offset >= int(mr.get("total", 0)):
            return list(races.values())
        time.sleep(0.4)


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    year = datetime.now(timezone.utc).year
    for season in (year - 1, year, year + 1):
        for kind in ("", "results", "qualifying", "sprint"):
            p = ROOT / f"{season}{'_' + kind if kind else '_schedule'}.json"
            if p.exists() and season < year - 0 and kind and (datetime.now(timezone.utc) - datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)).days < 30:
                continue   # last season's results don't change
            if kind and season > year:
                continue
            data = _get(f"{season}.json") if not kind else _paged(f"{season}/{kind}")
            if data is not None:
                p.write_text(json.dumps(data if kind else data["MRData"]["RaceTable"]["Races"]))
            time.sleep(0.4)
    print("F1 data fetched")


def _load(season, kind):
    p = ROOT / f"{season}_{kind}.json"
    return json.loads(p.read_text()) if p.exists() else []


def driver_name(d):
    return f"{d.get('givenName', '')} {d.get('familyName', '')}".strip()


def fit_ratings(orders):
    """Plackett-Luce ratings from finishing orders. orders: list of (weight, [driverIds best first])."""
    ids = sorted({d for _, o in orders for d in o})
    ix = {d: i for i, d in enumerate(ids)}
    seqs = [(w, np.array([ix[d] for d in o])) for w, o in orders if len(o) > 1]

    def nll(theta):
        ll, grad = 0.0, np.zeros_like(theta)
        for w, s in seqs:
            t = theta[s]
            e = np.exp(t - t.max())
            tail = np.cumsum(e[::-1])[::-1]
            ll += w * (t.sum() - (np.log(tail) + t.max()).sum())
            # gradient
            g = np.ones(len(s))
            inv = 1 / tail
            g -= np.cumsum(inv) * e
            np.add.at(grad, s, w * g)
        reg = 0.05
        return -(ll - reg * (theta ** 2).sum()), -(grad - 2 * reg * theta)

    res = minimize(nll, np.zeros(len(ids)), jac=True, method="L-BFGS-B")
    th = res.x - res.x.mean()
    return dict(zip(ids, th))


def build():
    year = datetime.now(timezone.utc).year
    seasons = [year - 1, year]
    races = []
    for s in seasons:
        res = {r["round"]: r for r in _load(s, "results")}
        qual = {r["round"]: r for r in _load(s, "qualifying")}
        spr = {r["round"]: r for r in _load(s, "sprint")}
        for rnd in sorted(set(res) | set(qual), key=int):
            r = res.get(rnd) or qual.get(rnd)
            races.append({"season": s, "round": int(rnd), "name": r["raceName"], "date": r["date"],
                          "results": res.get(rnd, {}).get("Results", []), "quali": qual.get(rnd, {}).get("QualifyingResults", []),
                          "sprint": spr.get(rnd, {}).get("SprintResults", [])})
    if not races:
        print("F1: no data yet")
        return None
    races.sort(key=lambda r: (r["season"], r["round"]))
    done = [r for r in races if r["results"]]
    # who drives for whom: the latest race each driver started
    drivers, team_of, code_of = {}, {}, {}
    for r in done:
        for x in r["results"]:
            d = x["Driver"]
            drivers[d["driverId"]] = driver_name(d)
            code_of[d["driverId"]] = d.get("code") or d["familyName"][:3].upper()
            team_of[d["driverId"]] = x["Constructor"]["name"]
    # ratings: race orders (finishers, then retirements by laps) and qualifying orders, recent races count more
    orders, n = [], len(done)
    for i, r in enumerate(done):
        w = 0.5 ** ((n - 1 - i) / HALF_LIFE)
        fin = [x for x in r["results"] if x.get("status") in FINISHED or str(x.get("status", "")).startswith("+")]
        fin.sort(key=lambda x: int(x["position"]))
        orders.append((w, [x["Driver"]["driverId"] for x in fin]))
        q = sorted(r["quali"], key=lambda x: int(x["position"]))
        if q:
            orders.append((0.6 * w, [x["Driver"]["driverId"] for x in q]))
    theta = fit_ratings(orders)
    # reliability: retirement rate by team over the last 24 races, steadied toward 9%
    recent = done[-24:]
    dnf_t, start_t = defaultdict(float), defaultdict(float)
    for r in recent:
        for x in r["results"]:
            t = x["Constructor"]["name"]
            start_t[t] += 1
            st = str(x.get("status", ""))
            if not (st in FINISHED or st.startswith("+")) and "Disqualified" not in st:
                dnf_t[t] += 1
    dnf = {t: (dnf_t[t] + 0.09 * 20) / (start_t[t] + 20) for t in start_t}
    # the next race
    now = datetime.now(timezone.utc)
    sched = [(s, r) for s in (year, year + 1) for r in _load(s, "schedule")]
    nxt = None
    done_keys = {(r["season"], r["round"]) for r in done}
    for s, r in sched:
        when = datetime.fromisoformat(f"{r['date']}T{r.get('time', '14:00:00Z').replace('Z', '')}").replace(tzinfo=timezone.utc)
        if (int(r["season"]), int(r["round"])) not in done_keys and when > now - timedelta(hours=3):
            nxt = r
            break
    last_season = done[-1]["season"]
    lineup = [x["Driver"]["driverId"] for x in done[-1]["results"]]
    grid = {}
    if nxt:
        q = next((r for r in races if r["season"] == int(nxt["season"]) and r["round"] == int(nxt["round"]) and r["quali"]), None)
        if q:
            grid = {x["Driver"]["driverId"]: int(x["position"]) for x in q["quali"]}
            lineup = list(grid.keys())
    lineup = [d for d in lineup if d in theta]
    th = np.array([theta[d] for d in lineup])
    # starting position matters on top of pace once the grid is known
    gadj = np.array([-0.06 * (grid.get(d, 10.5) - 10.5) if grid else 0.0 for d in lineup])
    p_dnf = np.array([dnf.get(team_of[d], 0.09) for d in lineup])
    rng = np.random.default_rng(7)
    g = rng.gumbel(size=(N_SIM, len(lineup))) + th + gadj
    out_ = rng.random((N_SIM, len(lineup))) < p_dnf
    g[out_] -= 100
    order = np.argsort(-g, axis=1)
    pos = np.empty_like(order)
    rows = np.arange(N_SIM)[:, None]
    pos[rows, order] = np.arange(len(lineup))[None, :]
    finished = ~out_
    res = []
    for i, d in enumerate(lineup):
        p = pos[:, i]
        res.append({"id": d, "name": drivers[d], "code": code_of[d], "team": team_of[d], "theta": round(float(th[i] + gadj[i]), 4),
                    "dnf_rate": round(float(p_dnf[i]), 3), "grid": grid.get(d),
                    "p": {"win": round(float(((p == 0) & finished[:, i]).mean()), 4), "podium": round(float(((p < 3) & finished[:, i]).mean()), 4),
                          "top6": round(float(((p < 6) & finished[:, i]).mean()), 4), "points": round(float(((p < 10) & finished[:, i]).mean()), 4),
                          "dnf": round(float(out_[:, i].mean()), 4)}})
    res.sort(key=lambda r: -r["p"]["win"])
    # teammates head to head (who finishes ahead; both must finish)
    h2h = []
    by_team = defaultdict(list)
    for i, d in enumerate(lineup):
        by_team[team_of[d]].append(i)
    for t, ix in by_team.items():
        if len(ix) == 2:
            a, b = ix
            both = finished[:, a] & finished[:, b]
            pa = float(((pos[:, a] < pos[:, b]) & both).sum() / max(both.sum(), 1))
            h2h.append({"a": lineup[a], "b": lineup[b], "team": t, "p": round(pa, 3)})
    # standings for the latest season (races + sprints)
    pts_d, pts_t, wins = defaultdict(float), defaultdict(float), defaultdict(int)
    for r in races:
        if r["season"] != last_season:
            continue
        for x in r["results"] + r["sprint"]:
            pts_d[x["Driver"]["driverId"]] += float(x.get("points", 0)); pts_t[x["Constructor"]["name"]] += float(x.get("points", 0))
        for x in r["results"]:
            if x.get("position") == "1":
                wins[x["Driver"]["driverId"]] += 1
    standings = sorted([{"id": d, "name": drivers.get(d, d), "team": team_of.get(d, ""), "pts": p, "wins": wins[d]} for d, p in pts_d.items()], key=lambda x: -x["pts"])
    cons = sorted([{"team": t, "pts": p} for t, p in pts_t.items()], key=lambda x: -x["pts"])
    results = {}
    for r in done[-30:]:
        k = f"{r['season']}-{r['round']}"
        rs = sorted(r["results"], key=lambda x: int(x["position"]))
        results[k] = {"name": r["name"], "date": r["date"], "order": [x["Driver"]["driverId"] for x in rs],
                      "classified": [x["Driver"]["driverId"] for x in rs if str(x.get("positionText", "")).isdigit()],
                      "rows": [{"pos": x.get("positionText"), "id": x["Driver"]["driverId"], "name": drivers.get(x["Driver"]["driverId"]),
                                "team": x["Constructor"]["name"], "grid": int(x.get("grid") or 0), "status": x.get("status"), "pts": float(x.get("points", 0))} for x in rs]}
    cal = [{"season": int(r["season"]), "round": int(r["round"]), "name": r["raceName"], "date": r["date"],
            "country": r["Circuit"]["Location"].get("country", ""), "done": (int(r["season"]), int(r["round"])) in done_keys} for s, r in sched]
    data = {"generated": now.isoformat(timespec="minutes"), "season": last_season,
            "next": None if not nxt else {"season": int(nxt["season"]), "round": int(nxt["round"]), "key": f"{nxt['season']}-{nxt['round']}",
                                            "name": nxt["raceName"], "circuit": nxt["Circuit"]["circuitName"],
                                            "country": nxt["Circuit"]["Location"].get("country", ""), "date": nxt["date"], "time": nxt.get("time"),
                                            "grid_known": bool(grid), "new_season": int(nxt["season"]) != last_season},
            "drivers": res, "h2h": h2h, "standings": standings, "constructors": cons, "results": results, "calendar": cal,
            "last": results[f"{done[-1]['season']}-{done[-1]['round']}"] | {"key": f"{done[-1]['season']}-{done[-1]['round']}"}}
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"F1: {len(done)} races rated, next {data['next']['name'] if nxt else 'none scheduled yet'}, {len(res)} drivers")
    return data


if __name__ == "__main__":
    build()
