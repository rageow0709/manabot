import json
import os
import time
import requests
from anthropic import Anthropic

# --- CONFIGURATION & RISK PARAMETERS ---
MANIFOLD_API_BASE = "https://api.manifold.markets/v0"
MANIFOLD_API_KEY = os.environ.get("MANIFOLD_API_KEY")
LLM_API_KEY = os.environ.get("LLM_API_KEY")  # Your Anthropic API key

CLAUDE_MODEL = "claude-sonnet-4-5"
MAX_MARKETS_TO_EVALUATE = 3     # Max LLM calls per GitHub Action run
MIN_LIQUIDITY = 150             # Ignore illiquid markets
MIN_DAYS_TO_CLOSE = 1           # Ignore markets closing immediately
MAX_DAYS_TO_CLOSE = 21          # Don't lock up Mana for months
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
    """Stage 1: Filter markets using fast rule-based math."""
    resp = requests.get(
        f"{MANIFOLD_API_BASE}/markets",
        params={"limit": 100, "sort": "liquidity"},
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


def estimate_probability_with_llm(client, market):
    """Stage 2: Ask Claude for a calibrated probability estimate in JSON."""
    question = market.get("question", "")
    description = market.get("textDescription", "")[:1500]  # Trim long descriptions
    p_market = round(market.get("probability", 0.5), 3)

    prompt = f"""You are a calibrated superforecaster evaluating a prediction market.
Analyze the question, resolution criteria, and current market probability, then provide your independent probability estimate.

Question: {question}
Current Market Probability: {p_market}
Details / Resolution Criteria:
{description}

Respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{{"probability": 0.65, "reason": "One concise sentence explaining your estimate."}}"""

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=200,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = message.content[0].text.strip()
    # Strip markdown code fences if the model includes them
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()

    data = json.loads(raw_text)
    p_model = float(data["probability"])
    p_model = max(0.01, min(0.99, p_model))  # Clamp between 1% and 99%
    return p_model, data.get("reason", "")


def calculate_kelly_bet(p_model, p_market, balance):
    """Stage 3: Deterministic Quarter-Kelly sizing."""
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
    if not MANIFOLD_API_KEY or not LLM_API_KEY:
        raise ValueError("Missing MANIFOLD_API_KEY or LLM_API_KEY environment variables.")

    client = Anthropic(api_key=LLM_API_KEY)
    balance, traded_ids = get_bot_profile_and_positions()
    print(f"Current Balance: M${balance:.2f} | Previously traded markets: {len(traded_ids)}")

    if balance < MIN_BET_MANA:
        print("Insufficient Mana balance to place bets. Exiting.")
        return

    candidates = fetch_candidate_markets(traded_ids)
    print(f"Found {len(candidates)} candidate market(s) passing math filters.")

    for market in candidates:
        q = market["question"]
        p_market = market["probability"]
        print(f"\nEvaluating: {q} (Market: {p_market:.1%})")

        try:
            p_model, reason = estimate_probability_with_llm(client, market)
            print(f"Claude Estimate: {p_model:.1%} | Reason: {reason}")

            outcome, amount = calculate_kelly_bet(p_model, p_market, balance)
            if outcome and amount >= MIN_BET_MANA:
                result = place_bet(market["id"], outcome, amount)
                balance -= amount
                print(f"-> PLACED BET: M${amount} on {outcome} (Bet ID: {result.get('betId')})")
            else:
                print("-> SKIPPED: Edge below threshold or bet size too small.")
        except Exception as e:
            print(f"-> ERROR processing market {market['id']}: {e}")


if __name__ == "__main__":
    main()
