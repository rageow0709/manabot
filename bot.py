import datetime
import json
import os
import re
import time
import requests
from ddgs import DDGS
from google import genai
from google.genai import types

# --- CONFIGURATION & RISK PARAMETERS ---
MANIFOLD_API_BASE = "https://api." + "manifold.markets/v0"
MANIFOLD_API_KEY = os.environ.get("MANIFOLD_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

MODEL_FALLBACKS = [
    "gemma-4-31b-it",
    "gemini-2.5-flash-lite",
    "gemma-3-27b-it",
]
MAX_MARKETS_TO_EVALUATE = 3     # Max markets evaluated per run
MIN_LIQUIDITY = 150             # Ignore illiquid markets
MIN_DAYS_TO_CLOSE = 1           # Ignore markets closing immediately
MAX_DAYS_TO_CLOSE = 21          # Avoid locking Mana up for months
MIN_EDGE = 0.08                 # Require at least an 8% edge over market odds
KELLY_FRACTION = 0.25           # Quarter-Kelly for conservative bet sizing
MAX_BET_MANA = 25               # Hard cap per bet (in Mana)
MIN_BET_MANA = 5                # Minimum bet size


def get_headers():
    return {
        "Authorization": f"Key {MANIFOLD_API_KEY}",
        "Content-Type": "application/json",
    }


def get_bot_profile_and_positions():
    """Fetch bot's current balance and active positions to avoid duplicate bets."""
    me_resp = requests.get(f"{MANIFOLD_API_BASE}/me", headers=get_headers(), timeout=15)
    me_resp.raise_for_status()
    me = me_resp.json()

    bets_resp = requests.get(
        f"{MANIFOLD_API_BASE}/bets",
        params={"userId": me["id"], "limit": 500},
        timeout=15,
    )
    bets_resp.raise_for_status()
    traded_contract_ids = {b["contractId"] for b in bets_resp.json()}

    return me["balance"], traded_contract_ids


def fetch_candidate_markets(traded_contract_ids):
    resp = requests.get(
        f"{MANIFOLD_API_BASE}/search-markets",
        params={
            "limit": 100,
            "sort": "liquidity",
            "filter": "open",
            "contractType": "BINARY",
        },
        timeout=15,
    )
    resp.raise_for_status()
    markets = resp.json()

    now_ms = time.time() * 1000
    min_close_ms = now_ms + (MIN_DAYS_TO_CLOSE * 86400 * 1000)
    max_close_ms = now_ms + (MAX_DAYS_TO_CLOSE * 86400 * 1000)

    candidates = []
    for m in markets:
        # Only binary YES/NO markets that are still open
        if m.get("outcomeType") != "BINARY" or m.get("isResolved"):
            continue
        # Skip markets we already traded
        if m["id"] in traded_contract_ids:
            continue
        # Liquidity check
        if m.get("totalLiquidity", 0) < MIN_LIQUIDITY:
            continue
        # Closing window check
        close_time = m.get("closeTime", 0)
        if not (min_close_ms <= close_time <= max_close_ms):
            continue
        # Avoid extreme probabilities (<5% or >95%) where tail risk dominates
        prob = m.get("probability", 0.5)
        if not (0.05 <= prob <= 0.95):
            continue

        candidates.append(m)

    return candidates[:MAX_MARKETS_TO_EVALUATE]


def fetch_live_context(question):
    """Stage 2: Pull recent news and web snippets via ddgs."""
    clean_query = re.sub(r"[^\w\s\-']", "", question).strip()
    snippets = []

    try:
        with DDGS(timeout=10) as ddgs:
            # 1. Recent news articles (past month)
            news_results = ddgs.news(clean_query, timelimit="m", max_results=3) or []
            for item in news_results:
                date_str = item.get("date", "")[:10]
                title = item.get("title", "")
                body = item.get("body", "")[:220]
                snippets.append(f"[NEWS {date_str}] {title}: {body}")

            # 2. General web search fallback/supplement
            web_results = ddgs.text(clean_query, max_results=3) or []
            for item in web_results:
                title = item.get("title", "")
                body = item.get("body", "")[:220]
                snippets.append(f"[WEB] {title}: {body}")
    except Exception as e:
        print(f"  [Search Warning] ddgs lookup failed: {e}")

    if not snippets:
        return "No live search results found; rely on base rates and description."

    # Keep total context compact to stay well within Gemma's 16K TPM limit
    return "\n".join(snippets[:5])[:1600]


def estimate_probability_with_gemma(client, market, live_context):
    """Stage 3: Ask Gemma/Gemini for a calibrated probability with automatic fallback."""
    question = market.get("question", "")
    description = market.get("textDescription", "")[:1200]
    p_market = round(market.get("probability", 0.5), 3)
    today_str = datetime.date.today().isoformat()

    prompt = f"""You are a calibrated superforecaster evaluating a prediction market on {today_str}.
Analyze the question, resolution criteria, live search context, and current market probability, then provide your independent probability estimate.

Question: {question}
Current Market Probability: {p_market}

Resolution Criteria / Details:
{description}

Live Web & News Context:
{live_context}

Respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{{"probability": 0.65, "reason": "One concise sentence explaining your estimate."}}"""

    last_error = None
    for model_name in MODEL_FALLBACKS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=200,
                ),
            )
            raw_text = response.text.strip()
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if not match:
                raise ValueError(f"Could not parse JSON from {model_name}: {raw_text}")

            data = json.loads(match.group(0))
            p_model = max(0.01, min(0.99, float(data["probability"])))
            return p_model, f"[{model_name}] {data.get('reason', '')}"
        except Exception as e:
            last_error = e
            print(f"  [Model Warning] {model_name} failed ({e}), trying next fallback...")
            time.sleep(2)

    raise RuntimeError(f"All fallback models failed. Last error: {last_error}")


def calculate_kelly_bet(p_model, p_market, balance):
    """Stage 4: Deterministic Quarter-Kelly sizing."""
    edge = p_model - p_market
    if abs(edge) < MIN_EDGE:
        return None, 0

    if edge > 0:
        outcome = "YES"
        f_star = (p_model - p_market) / (1.0 - p_market)
    else:
        outcome = "NO"
        q_model = 1.0 - p_model
        q_market = 1.0 - p_market
        f_star = (q_model - q_market) / (1.0 - q_market)

    bet_amount = round(balance * f_star * KELLY_FRACTION)
    bet_amount = min(bet_amount, MAX_BET_MANA, int(balance))

    if bet_amount < MIN_BET_MANA:
        return None, 0

    return outcome, bet_amount


def place_bet(contract_id, outcome, amount):
    """Execute trade on Manifold."""
    payload = {
        "contractId": contract_id,
        "outcome": outcome,
        "amount": amount,
    }
    resp = requests.post(
        f"{MANIFOLD_API_BASE}/bet",
        headers=get_headers(),
        json=payload,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    if not MANIFOLD_API_KEY or not GEMINI_API_KEY:
        raise ValueError("Missing MANIFOLD_API_KEY or GEMINI_API_KEY environment variables.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    balance, traded_ids = get_bot_profile_and_positions()
    print(f"Current Balance: M${balance:.2f} | Previously traded markets: {len(traded_ids)}")

    if balance < MIN_BET_MANA:
        print("Insufficient Mana balance to place bets. Exiting.")
        return

    candidates = fetch_candidate_markets(traded_ids)
    print(f"Found {len(candidates)} candidate market(s) passing math filters.")

    for i, market in enumerate(candidates):
        q = market["question"]
        p_market = market["probability"]
        print(f"\n[{i+1}/{len(candidates)}] Evaluating: {q} (Market: {p_market:.1%})")

        try:
            live_context = fetch_live_context(q)
            p_model, reason = estimate_probability_with_gemma(client, market, live_context)
            print(f"  Gemma Estimate: {p_model:.1%} | Reason: {reason}")

            outcome, amount = calculate_kelly_bet(p_model, p_market, balance)
            if outcome and amount >= MIN_BET_MANA:
                result = place_bet(market["id"], outcome, amount)
                balance -= amount
                print(f"  -> PLACED BET: M${amount} on {outcome} (Bet ID: {result.get('betId')})")
            else:
                print("  -> SKIPPED: Edge below threshold or bet size too small.")
        except Exception as e:
            print(f"  -> ERROR processing market {market['id']}: {e}")

        # Small pause between markets to respect per-minute rate limits
        if i < len(candidates) - 1:
            time.sleep(3)


if __name__ == "__main__":
    main()
