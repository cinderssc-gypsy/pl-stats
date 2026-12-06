"""Build app/data.json: next-gameweek predictions, team pages, player pages,
league table and the backtest accuracy report."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
from data import RAW, has_api, load_current, load_current_api, load_history
from model import STATS, StatModel, goal_markets, lines_near, match_distribution, over, total_pmf

OUT = Path(__file__).resolve().parent.parent / "app" / "data.json"
LABEL = {"goals": "Goals", "shots": "Shots", "sot": "Shots on target", "fouls": "Fouls",
         "corners": "Corners", "cards": "Cards"}


def r3(x):
    return round(float(x), 3)


def fixture_block(models, home, away):
    out = {"home": home, "away": away, "stats": {}}
    mh, ma, ph, pa = match_distribution(models["goals"], home, away)
    out["goals"] = {k: (r3(v) if not isinstance(v, list) else v) for k, v in goal_markets(ph, pa).items()}
    out["goals"]["likely_scores"] = [{"score": s["score"], "p": r3(s["p"])} for s in out["goals"]["likely_scores"]]
    for stat in STATS:
        mh, ma, ph, pa = match_distribution(models[stat], home, away)
        tot = total_pmf(ph, pa)
        out["stats"][stat] = {
            "label": LABEL[stat], "home_exp": round(mh, 2), "away_exp": round(ma, 2),
            "total_lines": [{"line": l, "over": r3(over(tot, l))} for l in lines_near(mh + ma)],
            "home_lines": [{"line": l, "over": r3(over(ph, l))} for l in lines_near(mh, 2)],
            "away_lines": [{"line": l, "over": r3(over(pa, l))} for l in lines_near(ma, 2)],
        }
    return out


def team_rates(models, team, teams):
    opps = [t for t in teams if t != team]
    rates = {}
    for stat, m in models.items():
        f = np.mean([m.mu(team, o, h) for o in opps for h in (0, 1)])
        a = np.mean([m.mu(o, team, h) for o in opps for h in (0, 1)])
        rates[stat] = {"for": round(f, 2), "against": round(a, 2)}
    return rates


def table(cur, teams):
    rows = {t: dict(team=t, p=0, w=0, d=0, l=0, gf=0, ga=0, pts=0, cards=0, cs=0, form=[]) for t in teams}
    for _, m in cur[cur.finished].sort_values("date").iterrows():
        for side, opp, gf, ga, cards in ((m.home, m.away, m.hg, m.ag, m.hcards), (m.away, m.home, m.ag, m.hg, m.acards)):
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


def players(models, fixtures, next_gw):
    gw = pd.read_csv(RAW / "fpl-2026-27.csv")
    gw = gw[gw.GW < next_gw]
    raw = pd.read_csv(RAW / "fpl27-players_raw.csv")
    teams = pd.read_csv(RAW / "fpl27-teams.csv")
    team_name = dict(zip(teams.id, teams.name))
    status = dict(zip(raw.id, raw.status))
    agg = gw.groupby(["element", "name", "team", "position"]).agg(
        apps=("minutes", lambda s: int((s > 0).sum())), mins=("minutes", "sum"),
        goals=("goals_scored", "sum"), assists=("assists", "sum"),
        xg=("expected_goals", "sum"), xa=("expected_assists", "sum"),
        yc=("yellow_cards", "sum"), rc=("red_cards", "sum"), starts=("starts", "sum"),
        dc=("defensive_contribution", "sum")).reset_index()
    last3 = gw[gw.GW >= next_gw - 3].groupby("element").minutes.mean()
    agg["exp_mins"] = agg.element.map(last3).fillna(0).clip(upper=90)
    team_xg = agg.groupby("team").xg.sum()
    league_card90 = agg.yc.sum() / (agg.mins.sum() / 90)

    opp_of, lam_of, card_of, card_avg = {}, {}, {}, {}
    for f in fixtures:
        for side, opp in (("home", "away"), ("away", "home")):
            t = f[side]
            opp_of[t] = f[opp]
            lam_of[t] = f["stats"]["goals"][f"{side}_exp"]
            card_of[t] = f["stats"]["cards"][f"{side}_exp"]
    for t in opp_of:
        card_avg[t] = np.mean([models["cards"].mu(t, o, h) for o in opp_of for h in (0, 1) if o != t])

    out = []
    for _, p in agg.iterrows():
        rec = {k: (int(p[k]) if k in ("apps", "mins", "goals", "assists", "yc", "rc", "starts", "dc") else p[k])
               for k in ("name", "team", "position", "apps", "mins", "goals", "assists", "yc", "rc", "starts", "dc")}
        rec.update(xg=round(p.xg, 2), xa=round(p.xa, 2), exp_mins=round(p.exp_mins),
                   status=status.get(p.element, "a"))
        frac = p.exp_mins / 90
        if status.get(p.element, "a") in ("i", "s", "u", "n"):  # injured/suspended/unavailable
            frac = 0
        t = p.team
        if t in lam_of and frac > 0:
            share = p.xg / team_xg[t] if team_xg[t] > 0 else 0
            rec["next_opp"] = opp_of[t]
            rec["p_score"] = r3(1 - math.exp(-lam_of[t] * share * frac / max(
                agg[agg.team == t].exp_mins.sum() / 990, 0.5)))
            rate90 = (p.yc + p.rc + league_card90 * 5) / (p.mins / 90 + 5)  # shrink to league rate
            rec["p_card"] = r3(1 - math.exp(-rate90 * frac * card_of[t] / card_avg[t]))
        out.append(rec)
    return [p for p in out if p["mins"] > 0]


def fixture_context(models, fixtures):
    ctx = {}
    for f in fixtures:
        for side, opp in (("home", "away"), ("away", "home")):
            t = f[side]
            c = {"opp": f[opp]}
            for stat in STATS:
                m = models[stat]
                avg = np.mean([m.mu(t, o, h) for o in models["goals"].teams for h in (0, 1) if o != t])
                avg_against = np.mean([m.mu(o, t, h) for o in models["goals"].teams for h in (0, 1) if o != t])
                c[stat] = f["stats"][stat][f"{side}_exp"]
                c[stat + "_for_mult"] = c[stat] / avg
                c[stat + "_vs_mult"] = f["stats"][stat][f"{opp}_exp"] / avg_against
            ctx[t] = c
    return ctx


def poisson_atleast(lam, k):
    return 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k))


def players_api(models, fixtures, pl, next_gw):
    """Player season stats + next-match chances from API-Football player data."""
    pl = pl[pl.minutes > 0]
    status = {}
    try:  # injury flags from FPL (best effort, matched on team + surname)
        raw = pd.read_csv(RAW / "fpl27-players_raw.csv")
        tn = dict(zip(pd.read_csv(RAW / "fpl27-teams.csv").id, pd.read_csv(RAW / "fpl27-teams.csv").name))
        for _, r in raw.iterrows():
            status[(tn[r.team], str(r.second_name).split()[-1].lower())] = r.status
    except Exception:
        pass
    agg = pl.groupby(["pid", "name", "team"]).agg(
        position=("position", lambda s: s.mode().iat[0]), apps=("minutes", "size"), mins=("minutes", "sum"),
        starts=("started", "sum"), goals=("goals", "sum"), assists=("assists", "sum"), shots=("shots", "sum"),
        sot=("sot", "sum"), fouls=("fouls", "sum"), fouled=("fouled", "sum"), yc=("yc", "sum"), rc=("rc", "sum"),
    ).reset_index()
    # a player's team = the team of his latest match (handles transfers)
    latest = pl.sort_values("date").groupby("pid").team.last()
    agg = agg[agg.team == agg.pid.map(latest)]
    team_dates = pl.groupby("team").date.apply(lambda d: sorted(d.unique())[-3:])
    recent = {}
    for t, dates in team_dates.items():
        sub = pl[(pl.team == t) & (pl.date.isin(dates))]
        recent.update((sub.groupby("pid").minutes.sum() / len(dates)).to_dict())
    agg["exp_mins"] = agg.pid.map(recent).fillna(0).clip(upper=90)
    ctx = fixture_context(models, fixtures)
    out = []
    for pos, grp in agg.groupby("position"):
        prior = {k: grp[k].sum() / max(grp.mins.sum() / 90, 1) for k in ("shots", "sot", "fouls", "fouled", "yc")}
        for _, p in grp.iterrows():
            rec = {k: p[k] for k in ("name", "team", "position")}
            rec.update({k: int(p[k]) for k in ("apps", "mins", "starts", "goals", "assists", "shots", "sot", "fouls", "fouled", "yc", "rc")})
            rec["exp_mins"] = int(round(p.exp_mins))
            rec["status"] = status.get((p.team, str(p["name"]).split()[-1].lower()), "a")
            frac = 0 if rec["status"] in ("i", "s", "u", "n") else p.exp_mins / 90
            c = ctx.get(p.team)
            if c and frac > 0:
                w = p.mins / 90
                rate = {k: (p[k] + prior[k] * 3) / (w + 3) for k in prior}  # shrink to position average
                team_sot = pl[pl.team == p.team].sot.sum()
                share = (p.sot + 0.5 * p.goals + 1) / (team_sot + 0.5 * pl[pl.team == p.team].goals.sum() + 11)
                rec["next_opp"] = c["opp"]
                rec["p_score"] = r3(1 - math.exp(-c["goals"] * share * frac))
                rec["p_sot"] = r3(poisson_atleast(rate["sot"] * frac * c["sot_for_mult"], 1))
                rec["p_shot2"] = r3(poisson_atleast(rate["shots"] * frac * c["shots_for_mult"], 2))
                rec["p_foul"] = r3(poisson_atleast(rate["fouls"] * frac * c["fouls_for_mult"], 1))
                rec["p_fouled"] = r3(poisson_atleast(rate["fouled"] * frac * c["fouls_vs_mult"], 1))
                rec["p_card"] = r3(poisson_atleast(rate["yc"] * frac * c["cards_for_mult"], 1))
            out.append(rec)
    return out


def results_and_fixtures(cur):
    """Every fixture of the season, with full results for finished ones (used by the bet tracker)."""
    names = {}
    try:
        raw = pd.read_csv(RAW / "fpl27-players_raw.csv")
        names = {int(i): f"{f} {s}" for i, f, s in zip(raw.id, raw.first_name, raw.second_name)}
    except Exception:
        pass
    num = lambda v: None if pd.isna(v) else int(v)
    out = []
    for _, m in cur.sort_values("date").iterrows():
        f = {"id": f"{m.home}|{m.away}", "gw": num(m.gw), "kickoff": m.date.isoformat() + "Z",
             "home": m.home, "away": m.away, "done": bool(m.finished)}
        if m.finished and not pd.isna(m.hg):
            f["r"] = {k: num(m[c]) for k, c in (("hg", "hg"), ("ag", "ag"), ("hc", "hc"), ("ac", "ac"),
                                                 ("hk", "hcards"), ("ak", "acards"), ("hs", "hs"), ("as", "as_"),
                                                 ("hst", "hst"), ("ast", "ast"), ("hf", "hf"), ("af", "af"))}
            if m.get("players_known", False):
                f["r"]["scorers"] = sorted({names.get(int(e), str(e)) for e in m.scorers})
                f["r"]["carded"] = sorted({names.get(int(e), str(e)) for e in m.carded})
        out.append(f)
    return out


def main():
    hist = load_history()
    live = has_api()
    if live:
        cur, pl = load_current_api()
    else:
        cur, _ = load_current()
    done = cur[cur.finished]
    allm = pd.concat([hist, done], ignore_index=True)
    upcoming = cur[~cur.finished]
    if live or (RAW / "season-2627.csv").exists():  # skip postponed games stuck in the past
        upcoming = upcoming[upcoming.date >= pd.Timestamp.now() - pd.Timedelta(hours=3)]
    next_gw = int(upcoming.gw.min())
    nxt = upcoming[upcoming.gw == next_gw].sort_values("date")
    as_of = nxt.date.min()
    models = {s: StatModel(s).fit(allm, as_of) for s in STATS}
    teams = sorted(set(cur.home))

    fixtures = []
    for _, m in nxt.iterrows():
        f = fixture_block(models, m.home, m.away)
        f["kickoff"] = m.date.isoformat() + "Z"
        fixtures.append(f)

    bt = backtest.run("2526")
    data = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "season": "2026/27", "data_through_gw": next_gw - 1, "next_gw": next_gw,
        "source_note": "Live data from API-Football, with match history from Football-Data (2019/20-2025/26)." if live else ("Match stats, xG, referees and bookmaker odds from Football-Data (2019/20 to now). Player minutes, goals, "
                        "cards, xG and injury news from FPL. Player shots and fouls from ESPN."
                        if (RAW / "season-2627.csv").exists() else
                        "Sample build: match history from Football-Data (2019/20-2025/26), "
                        "this season's results, cards and player minutes from FPL data."),
        "fixtures": fixtures,
        "table": table(cur, teams),
        "teams": {t: team_rates(models, t, teams) for t in teams},
        "players": players_api(models, fixtures, pl, next_gw) if live else players(models, fixtures, next_gw),
        "live": live,
        "season_fixtures": results_and_fixtures(cur),
        "accuracy": bt,
    }
    try:  # lineups, squads, props, simulator inputs, odds, refs... (never block the core update)
        import extras
        extras.build(data, models, allm, next_gw)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"extras failed: {e}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), default=float))
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB), GW{next_gw}, {len(fixtures)} fixtures, {len(data['players'])} players")
    try:  # Championship, League One/Two, La Liga, Serie A, Bundesliga, European cups, MLS, internationals
        import comps
        for f in data["fixtures"]:
            f.setdefault("comp", "PL")
        comps.build_all(data)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"other competitions failed: {e}")
    try:
        import f1
        f1.build()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"F1 failed: {e}")


if __name__ == "__main__":
    main()
    try:
        import nba_build
        nba_build.main()
    except Exception as e:  # NBA problems must never stop the football update
        print(f"NBA build failed: {e}")
