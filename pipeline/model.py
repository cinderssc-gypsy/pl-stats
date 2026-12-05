"""Team stat model for Premier League predictions.

For every stat (goals, shots, shots on target, fouls, corners, cards) we fit a
Poisson regression where a team's expected count against an opponent is

    log(mu) = base + attack[team] + defence[opponent] + home_advantage (+ referee)

Older matches count for less (exponential time decay). Counts that vary more
than a Poisson allows (corners, fouls, cards...) use a negative binomial with a
fitted dispersion, so the probabilities aren't over-confident.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import PoissonRegressor

# stat key -> (home column, away column)
STATS = {
    "goals": ("hg", "ag"),
    "shots": ("hs", "as_"),
    "sot": ("hst", "ast"),
    "fouls": ("hf", "af"),
    "corners": ("hc", "ac"),
    "cards": ("hcards", "acards"),
}
USE_REFEREE = {"cards", "fouls"}
HALF_LIFE_DAYS = 240
ALPHA = 0.01


def _long(matches: pd.DataFrame, stat: str) -> pd.DataFrame:
    hcol, acol = STATS[stat]
    m = matches.dropna(subset=[hcol, acol])
    home = pd.DataFrame({"team": m.home, "opp": m.away, "home": 1, "y": m[hcol],
                         "date": m.date, "ref": m.ref})
    away = pd.DataFrame({"team": m.away, "opp": m.home, "home": 0, "y": m[acol],
                         "date": m.date, "ref": m.ref})
    return pd.concat([home, away], ignore_index=True)


class StatModel:
    def __init__(self, stat: str):
        self.stat = stat
        self.dispersion = None  # None => Poisson

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp):
        df = _long(matches[matches.date < as_of], self.stat)
        age = (as_of - df.date).dt.days.clip(lower=0)
        w = 0.5 ** (age / HALF_LIFE_DAYS)
        self.teams = sorted(set(df.team) | set(df.opp))
        self.refs = sorted(df.ref.dropna().unique()) if self.stat in USE_REFEREE else []
        X = self._design(df)
        self.reg = PoissonRegressor(alpha=ALPHA, max_iter=1000)
        self.reg.fit(X, df.y.values, sample_weight=w.values / w.mean())
        mu = self.reg.predict(X)
        # method-of-moments NB dispersion: Var = mu + mu^2 / k
        resid2 = (df.y.values - mu) ** 2 - mu
        excess = np.average(resid2, weights=w) / np.average(mu ** 2, weights=w)
        self.dispersion = (1 / excess) if excess > 0.01 else None
        self.mean_y = np.average(df.y, weights=w)
        self._impute_new_teams()
        return self

    def _design(self, df):
        ti = {t: i for i, t in enumerate(self.teams)}
        ri = {r: i for i, r in enumerate(self.refs)}
        n, T, R = len(df), len(self.teams), len(self.refs)
        X = np.zeros((n, 2 * T + 1 + R))
        for row, (t, o, h, r) in enumerate(zip(df.team, df.opp, df.home, df.ref)):
            if t in ti:
                X[row, ti[t]] = 1
            if o in ti:
                X[row, T + ti[o]] = 1
            X[row, 2 * T] = h
            if r in ri:
                X[row, 2 * T + 1 + ri[r]] = 1
        return X

    def _impute_new_teams(self):
        """Teams the model has never seen (e.g. promoted) get the average of
        the 5 weakest attack and defence ratings - promoted sides usually start
        near the bottom. Done lazily in mu()."""
        T = len(self.teams)
        c = self.reg.coef_
        att, dfn = c[:T], c[T:2 * T]
        if self.stat in ("fouls", "cards"):  # 'weak' isn't meaningful; use average
            self.new_att, self.new_def = 0.0, 0.0
        else:
            self.new_att = float(np.sort(att)[:5].mean())   # low attack output
            self.new_def = float(np.sort(dfn)[-5:].mean())  # concede a lot

    def coefs(self, team):
        T = len(self.teams)
        if team in self.teams:
            i = self.teams.index(team)
            return self.reg.coef_[i], self.reg.coef_[T + i]
        return self.new_att, self.new_def

    def mu(self, team, opp, home, ref=None):
        T = len(self.teams)
        a, _ = self.coefs(team)
        _, d = self.coefs(opp)
        z = self.reg.intercept_ + a + d + self.reg.coef_[2 * T] * home
        if ref in self.refs:
            z += self.reg.coef_[2 * T + 1 + self.refs.index(ref)]
        return float(np.exp(z))

    def pmf(self, mu, kmax=60):
        k = np.arange(kmax + 1)
        if self.dispersion is None:
            return stats.poisson.pmf(k, mu)
        r = self.dispersion
        return stats.nbinom.pmf(k, r, r / (r + mu))


def match_distribution(model: StatModel, home, away, ref=None, kmax=60):
    mh = model.mu(home, away, 1, ref)
    ma = model.mu(away, home, 0, ref)
    ph, pa = model.pmf(mh, kmax), model.pmf(ma, kmax)
    return mh, ma, ph, pa


def over(p, line):
    return float(p[int(np.floor(line)) + 1:].sum())


def goal_markets(ph, pa):
    grid = np.outer(ph[:11], pa[:11])
    grid /= grid.sum()
    hw = np.tril(grid, -1).sum()
    dr = np.trace(grid)
    aw = np.triu(grid, 1).sum()
    n = len(grid)
    tot = np.zeros(2 * n - 1)
    for i in range(n):
        tot[i:i + n] += grid[i]
    btts = 1 - grid[0, :].sum() - grid[:, 0].sum() + grid[0, 0]
    flat = [(grid[i, j], f"{i}-{j}") for i in range(7) for j in range(7)]
    top = sorted(flat, reverse=True)[:3]
    return {
        "home_win": hw, "draw": dr, "away_win": aw,
        "over_1_5": float(tot[2:].sum()), "over_2_5": float(tot[3:].sum()),
        "over_3_5": float(tot[4:].sum()), "btts": float(btts),
        "home_clean_sheet": float(pa[0]), "away_clean_sheet": float(ph[0]),
        "likely_scores": [{"score": s, "p": float(p)} for p, s in top],
    }


def total_pmf(ph, pa):
    return np.convolve(ph, pa)[: len(ph)]


def lines_near(mean, n=3):
    base = np.floor(mean) + 0.5
    return [float(base + d) for d in range(-(n // 2), n - n // 2)]
