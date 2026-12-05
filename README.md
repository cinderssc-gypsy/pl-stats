# PL Stats

Personal Premier League stats and predictions app for Android.

- **Data:** this season from API-Football (free plan), past seasons from Football-Data, injury flags from FPL.
- **Predictions:** team models for goals, shots, shots on target, corners, fouls and cards, refreshed every day; player chances to score, have a shot on target, commit or win a foul, or be carded.
- **Accuracy:** tested on the 2025/26 season, shown in the app's Accuracy tab.

## One-off setup (see app.yml)

1. **Add your API key:** Settings → Secrets and variables → Actions → New repository secret. Name: `API_FOOTBALL_KEY`, value: your key.
2. **Turn on the data feed:** Settings → Pages → Source: **GitHub Actions**.
3. **First data update:** Actions → *Update stats and predictions* → Run workflow. The first run loads this season gradually (about 45 matches a day on the free plan); after that, each day only fetches new matches.
4. **Build the app:** Actions → *Build Android app* → Run workflow. When it finishes, open Releases → *Latest app* on your phone and download `PL-Stats.apk`.

## How it fits together

| Folder | What's in it |
|---|---|
| `pipeline/` | `fetch_api.py` downloads new matches, `model.py` is the prediction model, `backtest.py` tests it, `build.py` writes `app/data.json` |
| `app/` | The app itself (`index.html`) and its data |
| `android/` | Wraps the app as an Android APK (Capacitor) |
| `data/` | Match history and the API cache |

The app reads its data from `https://cinderssc-gypsy.github.io/pl-stats/data.json`, so new stats and predictions appear without reinstalling. Only changes to the app's screens need a new APK; uninstall the old one first, because each build is signed with a new test key.
