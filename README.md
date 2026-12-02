# Sleeper Playoff Calculator

Free fantasy football playoff odds for all of your Sleeper NFL leagues, including leagues that play against the league median. No Sleeper login, password, or API key is needed.

## Run in Google Colab (no installation)

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Open notebook → GitHub** and paste this repository's URL. Select `sleeper_playoff_calculator.ipynb`. Alternatively, download the `.ipynb` file from this repository and use Colab's Upload tab.
3. Select **Runtime → Run all**, or click the play button beside the code cell. If Colab warns that the notebook comes from GitHub, review the source before running it.
4. Enter your Sleeper username, NFL season (press Enter for the suggested year), and last fully completed regular-season week. For example, if Week 12 is finished and Week 13 has not finished, enter `12`.
5. View the output below the code cell. Use the Files panel on the left to download `all_leagues_playoff_report.txt` and, if your teams were found, `my_playoff_odds.csv`.

Repeat each week with the new completed week. You do not need to edit the notebook.

## What it calculates

- Automatically discovers all NFL leagues for your username and season.
- 100,000 simulated finishes per supported league using historical weekly scores.
- Playoff odds, current seeds, No. 1 seed odds, and first-round bye odds where applicable.
- Remaining-record scenarios for each team: H2H only or combined H2H + median, depending on league settings.
- Individual matchup scenarios, median/H2H finish breakdown, and next-week rooting guide for your own teams.
- Exhaustive record-path clinching/elimination bounds for supported H2H leagues with no more than 20 remaining matchups.

For example, with two weeks left, H2H leagues have 2–0, 1–1, and 0–2 scenarios; median leagues have 4–0, 3–1, 2–2, 1–3, and 0–4 scenarios.

## Run locally (optional)

```sh
python -m pip install -r requirements.txt
python sleeper_playoff_calculator.py
```

## How to interpret the results

These are historical-score Monte Carlo estimates, not live lineup projections. Future scores are modeled using each team's scoring history, with means and variances partially pooled across the league. The model ranks teams by record, points for, and points against, with division-winner priority where applicable. It assumes standard playoff brackets; custom commissioner rules and manual bracket changes are not modeled. Choose a completed week (at least Week 2); the same baseline applies to every league. Leagues without configured playoffs, unsupported schedules, or leagues whose regular season ended before the baseline are skipped. Playoff bracket outcomes are not modeled.

Observed 0% or 100% is not proof of elimination or clinching. Exact H2H checks assume no future matchup ties and use best/worst record-tiebreak bounds. Median leagues use simulation only. Conditional finish tables exclude future ties, and rare scenarios with no samples are labeled accordingly. The rooting guide compares conditional odds for one matchup's possible winners; it is not an additive change from baseline.

The script reads public data from the [Sleeper API](https://docs.sleeper.com/). Reports contain league/team names and standings; only share reports if you are comfortable sharing those details. This project is unofficial and is not affiliated with Sleeper.
