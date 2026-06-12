import os
from datetime import datetime, date, timezone
from typing import Optional, List, Dict, Any, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query

load_dotenv()

BACKEND_API_KEY = os.getenv("BACKEND_API_KEY", "")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")

app = FastAPI(
    title="MLB Daily Edge API",
    version="1.0.0",
    description="Verified MLB daily prediction backend for Custom GPT Actions."
)


# -----------------------------
# Auth
# -----------------------------

def check_auth(authorization: Optional[str]) -> None:
    if not BACKEND_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Server BACKEND_API_KEY is not configured."
        )

    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header."
        )

    expected = "Bearer " + BACKEND_API_KEY

    if authorization != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key."
        )


# -----------------------------
# Odds math
# -----------------------------

def moneyline_to_implied_probability(price: int) -> float:
    """
    Convert American moneyline to implied probability before removing vig.

    Examples:
    -150 -> 0.6000
    +130 -> 0.4348
    """
    if price < 0:
        return abs(price) / float(abs(price) + 100)

    return 100.0 / float(price + 100)


def devig_two_way(prob_a: float, prob_b: float) -> Tuple[float, float]:
    """
    Remove vig from a two-way moneyline market.
    """
    total = prob_a + prob_b

    if total <= 0:
        return prob_a, prob_b

    return prob_a / total, prob_b / total


def american_price_average(prices: List[int]) -> Optional[int]:
    if not prices:
        return None

    return int(round(sum(prices) / float(len(prices))))


def collect_average_h2h_prices(bookmakers: List[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """
    Collect and average h2h/moneyline prices across books.

    Returns:
    {
      "Los Angeles Dodgers": -145,
      "San Francisco Giants": +122
    }
    """
    prices_by_team = {}

    for book in bookmakers:
        markets = book.get("markets", [])

        for market in markets:
            if market.get("key") != "h2h":
                continue

            outcomes = market.get("outcomes", [])

            for outcome in outcomes:
                team = outcome.get("name")
                price = outcome.get("price")

                if team is None or price is None:
                    continue

                if team not in prices_by_team:
                    prices_by_team[team] = []

                prices_by_team[team].append(int(price))

    if len(prices_by_team) < 2:
        return None

    averaged_prices = {}

    for team, prices in prices_by_team.items():
        avg_price = american_price_average(prices)

        if avg_price is not None:
            averaged_prices[team] = avg_price

    return averaged_prices


def get_market_probabilities(
    home_team: str,
    away_team: str,
    bookmakers: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Calculate average moneyline prices and vig-free implied probabilities.
    """
    avg_prices = collect_average_h2h_prices(bookmakers)

    if not avg_prices:
        return {
            "has_market": False,
            "home_price": None,
            "away_price": None,
            "home_market_probability": None,
            "away_market_probability": None,
            "market_favorite": None,
            "market_favorite_probability": None
        }

    if home_team not in avg_prices or away_team not in avg_prices:
        return {
            "has_market": False,
            "home_price": avg_prices.get(home_team),
            "away_price": avg_prices.get(away_team),
            "home_market_probability": None,
            "away_market_probability": None,
            "market_favorite": None,
            "market_favorite_probability": None
        }

    home_raw = moneyline_to_implied_probability(avg_prices[home_team])
    away_raw = moneyline_to_implied_probability(avg_prices[away_team])

    home_vig_free, away_vig_free = devig_two_way(home_raw, away_raw)

    if home_vig_free >= away_vig_free:
        favorite = home_team
        favorite_probability = home_vig_free
    else:
        favorite = away_team
        favorite_probability = away_vig_free

    return {
        "has_market": True,
        "home_price": avg_prices[home_team],
        "away_price": avg_prices[away_team],
        "home_market_probability": round(home_vig_free, 4),
        "away_market_probability": round(away_vig_free, 4),
        "market_favorite": favorite,
        "market_favorite_probability": round(favorite_probability, 4)
    }


# -----------------------------
# MVP model logic
# -----------------------------

def classify_prediction(
    final_probability: Optional[float],
    market_probability: Optional[float],
    data_quality_score: int,
    missing_or_uncertain_data: List[str]
) -> Dict[str, str]:
    """
    MVP classification.

    This first backend is odds-only.
    Since it has no independent baseball model yet,
    it should usually return Pass or No Pick.
    """
    if data_quality_score < 65:
        return {
            "confidence": "No Pick",
            "verdict": "No Pick"
        }

    if data_quality_score < 75:
        return {
            "confidence": "Pass",
            "verdict": "Pass"
        }

    if final_probability is None or market_probability is None:
        return {
            "confidence": "Pass",
            "verdict": "Pass"
        }

    edge = final_probability - market_probability

    if edge < 0.02:
        return {
            "confidence": "Pass",
            "verdict": "Pass"
        }

    if final_probability >= 0.60 and edge >= 0.04 and data_quality_score >= 90:
        return {
            "confidence": "Strong Lean",
            "verdict": "Strong Lean"
        }

    if final_probability >= 0.56 and edge >= 0.03 and data_quality_score >= 85:
        return {
            "confidence": "Lean",
            "verdict": "Lean"
        }

    if final_probability >= 0.53 and edge >= 0.02 and data_quality_score >= 75:
        return {
            "confidence": "Slight Lean",
            "verdict": "Slight Lean"
        }

    return {
        "confidence": "Pass",
        "verdict": "Pass"
    }


def convert_utc_to_timezone(iso_utc: str, timezone_str: str) -> datetime:
    """
    The Odds API returns commence_time like:
    2026-06-12T23:05:00Z
    """
    clean = iso_utc.replace("Z", "+00:00")
    utc_dt = datetime.fromisoformat(clean)
    return utc_dt.astimezone(ZoneInfo(timezone_str))


# -----------------------------
# External API calls
# -----------------------------

async def fetch_mlb_odds() -> List[Dict[str, Any]]:
    if not ODDS_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="ODDS_API_KEY is not configured."
        )

    url = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"

    params = {
        "regions": "us",
        "markets": "h2h",
        "oddsFormat": "american",
        "apiKey": ODDS_API_KEY
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(url, params=params)
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not reach The Odds API: " + str(exc)
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail="The Odds API error: " + str(response.status_code) + " " + response.text
        )

    return response.json()


# -----------------------------
# Routes
# -----------------------------

@app.get("/")
async def root() -> Dict[str, str]:
    return {
        "service": "MLB Daily Edge API",
        "status": "ok",
        "docs": "/docs"
    }


@app.get("/health")
async def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).isoformat()
    }


@app.get("/mlb/daily-predictions")
async def get_daily_mlb_predictions(
    game_date: date = Query(..., alias="date", description="Date in YYYY-MM-DD format."),
    timezone_str: str = Query("America/New_York", alias="timezone"),
    authorization: Optional[str] = Header(None)
) -> Dict[str, Any]:
    """
    Returns an MLB daily prediction board.

    MVP behavior:
    - Uses real market odds.
    - Converts moneylines into vig-free probabilities.
    - Returns Pass/No Pick because this version does not yet include pitchers,
      lineups, injuries, bullpen, weather, or an independent baseball model.
    """
    check_auth(authorization)

    try:
        ZoneInfo(timezone_str)
    except ZoneInfoNotFoundError:
        raise HTTPException(
            status_code=400,
            detail="Invalid timezone. Use an IANA timezone like America/New_York."
        )

    odds_games = await fetch_mlb_odds()

    target_date = game_date.isoformat()
    now_utc = datetime.now(timezone.utc).isoformat()

    games = []

    for game in odds_games:
        commence_time_utc = game.get("commence_time")

        if not commence_time_utc:
            continue

        local_start = convert_utc_to_timezone(commence_time_utc, timezone_str)
        local_date = local_start.date().isoformat()

        if local_date != target_date:
            continue

        home_team = game.get("home_team")
        away_team = game.get("away_team")
        bookmakers = game.get("bookmakers", [])

        if not home_team or not away_team:
            continue

        market = get_market_probabilities(
            home_team=home_team,
            away_team=away_team,
            bookmakers=bookmakers
        )

        missing_or_uncertain_data = [
            "probable_pitchers",
            "confirmed_lineups",
            "injuries",
            "bullpen_usage",
            "weather",
            "team_player_metrics",
            "independent_baseball_model"
        ]

        # MVP data quality is intentionally low because it only has odds.
        data_quality_score = 60

        most_likely_winner = market["market_favorite"]
        final_probability = market["market_favorite_probability"]
        market_probability = market["market_favorite_probability"]

        # Since this MVP uses only the market, it has zero independent model edge.
        if market_probability is not None:
            model_edge = 0.0
        else:
            model_edge = None

        classification = classify_prediction(
            final_probability=final_probability,
            market_probability=market_probability,
            data_quality_score=data_quality_score,
            missing_or_uncertain_data=missing_or_uncertain_data
        )

        games.append({
            "game_id": game.get("id"),
            "away_team": away_team,
            "home_team": home_team,
            "start_time": local_start.isoformat(),
            "status": "scheduled",
            "venue": None,

            "most_likely_winner": most_likely_winner,
            "final_calibrated_win_probability": final_probability,
            "market_implied_probability": market_probability,
            "model_edge": model_edge,

            "confidence": classification["confidence"],
            "verdict": classification["verdict"],
            "data_quality_score": data_quality_score,

            "odds": {
                "home_team": home_team,
                "away_team": away_team,
                "home_average_moneyline": market["home_price"],
                "away_average_moneyline": market["away_price"],
                "home_vig_free_probability": market["home_market_probability"],
                "away_vig_free_probability": market["away_market_probability"]
            },

            "top_factors": [
                "Current moneyline market indicates the listed team is more likely to win."
            ] if most_likely_winner else [],

            "risks": [
                "This MVP version is odds-only and does not yet include probable pitchers, lineups, injuries, weather, bullpen usage, or team/player metrics.",
                "Because there is no independent baseball model yet, this game is marked Pass or No Pick."
            ],

            "missing_or_uncertain_data": missing_or_uncertain_data,

            "data_freshness": {
                "odds_source": "The Odds API",
                "generated_at": now_utc
            }
        })

    return {
        "date": target_date,
        "timezone": timezone_str,
        "generated_at": now_utc,
        "overall_data_quality": "Poor - odds-only MVP",
        "games_found": len(games),
        "games": games
    }
