# MLB Edge Backend

FastAPI backend for MLB Daily Edge Analyst Custom GPT.

Version 1:
- Uses The Odds API for MLB moneyline odds.
- Converts moneylines into vig-free implied probabilities.
- Returns Pass / No Pick because this MVP does not yet include pitchers, lineups, injuries, bullpen usage, weather, or an independent baseball model.

Run locally:

uvicorn app.main:app --reload
