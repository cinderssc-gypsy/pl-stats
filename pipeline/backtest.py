"""Walk-forward backtest on the 2025/26 season: refit at the start of every month
using only matches played before then, predict that month's matches, compare."""
import json

import numpy as np
import pandas as pd

from data import load_history
from model import STATS, StatModel, goal_markets, match_distribution, over, total_pmf

MARKETS = {  # name -> (stat, kind, line)
    "Over 2.5 goals": ("goals", "total", 2.5),
    "Both teams to score": ("goals", "btts", None),
    "Over 9.5 corners": ("corners", "total", 9.5),
    "Over 3.5 cards": ("cards", "total", 3.5),
    "Over 8.5 shots on target": ("sot", "total", 8.5),
    "Over 21.5 fouls": ("fouls", "total", 21.5),
}


def base_rate(prior, name):
    stat, kind, line = MARKETS[name]
    if kind == "btts":
        return float(((prior.hg > 0) & (prior.ag > 0)).mean())
    h, a = STATS[stat]
    return float(((prior[h] + prior[a]) > line).mean())


def run(season="2526"):
    hist = load_history()
    test = hist[hist.season == season]
    months = pd.date_range(test.date.min().replace(day=1), test.date.max(), freq="MS")
    preds = []
    for start in months:
        end = start + pd.offsets.MonthBegin(1)
        block = test[(test.date >= start) & (test.date < end)]
        if block.empty:
            continue
        models = {s: StatModel(s).fit(hist, start) for s in STATS}
        for _, m in block.iterrows():
            row = {"date": m.date, "home": m.home, "away": m.away}
            _, _, ph, pa = match_distribution(models["goals"], m.home, m.away)
            g = goal_markets(ph, pa)
            row.update(pH=g["home_win"], pD=g["draw"], pA=g["away_win"])
            res = "H" if m.hg > m.ag else "D" if m.hg == m.ag else "A"
            row["res"] = res
            for name, (stat, kind, line) in MARKETS.items():
                if kind == "btts":
                    p, hit = g["btts"], (m.hg > 0 and m.ag > 0)
                else:
                    _, _, ph2, pa2 = match_distribution(models[stat], m.home, m.away)
                    hcol, acol = STATS[stat]
                    p, hit = over(total_pmf(ph2, pa2), line), (m[hcol] + m[acol]) > line
                row[f"p::{name}"], row[f"y::{name}"] = p, int(hit)
            preds.append(row)
    df = pd.DataFrame(preds)

    # 1X2 vs naive baseline (last 5 seasons' home/draw/away rates)
    prior = hist[hist.season < season]
    base = {k: np.mean(np.sign(prior.hg - prior.ag) == v) for k, v in (("H", 1), ("D", 0), ("A", -1))}
    p_true = df.apply(lambda r: r["p" + r.res], axis=1)
    b_true = df.res.map(base)
    picks = df[["pH", "pD", "pA"]].values.argmax(1)
    acc = np.mean(np.array(["H", "D", "A"])[picks] == df.res)
    summary = {
        "season": f"20{season[:2]}/{season[2:]}", "matches": len(df),
        "result": {
            "model_log_loss": round(float(-np.log(p_true).mean()), 3),
            "baseline_log_loss": round(float(-np.log(b_true).mean()), 3),
            "pick_accuracy": round(float(acc), 3),
        },
        "markets": [],
    }
    for name in MARKETS:
        p, y = df[f"p::{name}"], df[f"y::{name}"]
        bins = pd.cut(p, [0, .3, .45, .55, .7, 1.0])
        cal = [{"range": f"{int(iv.left*100)}-{int(iv.right*100)}%", "n": int(len(g)),
                "predicted": round(float(g.p.mean()), 3), "actual": round(float(g.y.mean()), 3)}
               for iv, g in pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True) if len(g) >= 5]
        brier = float(((p - y) ** 2).mean())
        # fair baseline: how often this happened in all earlier seasons
        hcol_stat = MARKETS[name]
        brier_base = float(((base_rate(prior, name) - y) ** 2).mean())
        summary["markets"].append({
            "market": name, "brier": round(brier, 4), "brier_baseline": round(brier_base, 4),
            "skill_pct": round(100 * (1 - brier / brier_base), 1),
            "avg_predicted": round(float(p.mean()), 3), "actual_rate": round(float(y.mean()), 3),
            "calibration": cal,
        })
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
