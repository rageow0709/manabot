"""Fast loop: math only, never calls an AI. Run it in the minutes between bot.py runs.
  python fast.py                              paper: print what it would do
  python fast.py --live                       trade
  python fast.py --live --minutes 25 --every 5
  python fast.py --live --until 1798300000    stop at that clock time (epoch seconds; the workflow uses this)
It follows the pairs bot.py has verified (a Manifold market and the same event on Kalshi or
Polymarket, listed in watch.json) and every few seconds compares the two prices:
  enter   when real money has moved and Manifold has not caught up yet
  exit    through a limit order kept at the real-money price, moved as that price moves
Holdings are read from Manifold itself, so it needs no state file and cannot disagree with bot.py.
"""
import sys
import time

import bot
from bot import (CAPS, MAX_GAP, MIN_EDGE, W_EXTERNAL, api, blend, cancel, open_orders, outdated, plan, place,
                 position, signal, tend)

CONFIRM = 2          # ticks in a row the gap must show before we act (ignores one-tick quote glitches)
COOLDOWN = 600       # seconds between our orders on one market
TEND_EVERY = 30      # seconds between exit-order adjustments on one market
BOOK_EVERY = 60      # seconds between full refreshes of holdings and balance
RUN_FRACTION = 0.15  # share of the balance one session may commit
MIN_HOURS = 1        # no new entries closer to the close than this


def opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def book(uid, ids):
    """Our bets on each market {id: [bets]}, from Manifold: the source of truth for what we hold."""
    return {cid: api("GET", "/bets", params={"userId": uid, "contractId": cid, "limit": 1000}) for cid in ids}


def recently_traded(uid):
    """Markets we bet on lately, in one call: catches positions bot.py opens while we are running."""
    try:
        return set(bot.get(f"{bot.MF}/get-user-contract-metrics-with-contracts", userId=uid, limit=100)["metricsByContract"])
    except Exception:
        return set()


def want(p, x, side):
    """Outcome to buy when the real-money price x and Manifold's p disagree enough, else None.
    Never the opposite of a position we hold: that one leaves through its exit order first."""
    gap = x - p
    if not MIN_EDGE <= abs(gap) <= MAX_GAP:
        return None  # in agreement, or so far apart the match itself is suspect
    out = "YES" if gap > 0 else "NO"
    return None if side and side != out else out


def main():
    live, every = "--live" in sys.argv, opt("--every", 5)
    end = opt("--until", time.time() + opt("--minutes", 25) * 60)
    if live and not bot.KEY:
        sys.exit("--live needs MANIFOLD_API_KEY")
    if end - time.time() < 30:
        return print("No time left in this cycle.")
    now = time.time() * 1000
    hedged = {cid for cid, pos in bot.load(bot.STATE, {}).items() if pos.get("hold")}  # arbitrage legs stay put
    pairs = {cid: w for cid, w in bot.load(bot.WATCH, {}).get("pairs", {}).items()
             if cid not in hedged and w["close"] > now}
    if not pairs:
        return print("Nothing to watch yet: bot.py adds pairs to watch.json as it verifies them.")
    off = "tracker" in bot.load(bot.TUNE, {}).get("off", [])
    ids, refs = sorted(pairs), {(w["src"], w["ref"]) for w in pairs.values()}
    me = api("GET", "/me") if bot.KEY else {"id": None, "balance": 1000}
    uid, balance = me["id"], me["balance"]
    open_mana = bot.exposure(uid, {}) if uid else 0
    budget = max(0, min(balance * RUN_FRACTION, bot.MAX_OPEN * (balance + open_mana) - open_mana))
    mine = bot.traded_ids(uid) & set(ids) if uid else set()  # only markets we ever traded need their bets read
    books, checked = book(uid, sorted(mine)), time.time()
    streak, last, tended, trades = {}, {}, {}, 0
    print(f"Watching {len(pairs)} pairs every {every:g}s for {(end - time.time()) / 60:.1f} min | M${balance:.0f} | "
          f"budget M${budget:.0f} | {'LIVE' if live else 'PAPER'}{' | tracker switched off by --score' if off else ''}")

    while time.time() < end:
        tick = time.time()
        try:
            if uid and tick - checked >= BOOK_EVERY:
                mine |= recently_traded(uid) & set(ids)
                books, balance, checked = book(uid, sorted(mine)), api("GET", "/me")["balance"], tick
            p_now, x_now, dirty = bot.probs(ids), bot.quotes(refs), set()
            for cid, w in pairs.items():
                p, x = p_now.get(cid), x_now.get((w["src"], w["ref"]))
                if p is None or x is None:
                    streak.pop(cid, None)
                    continue
                try:  # one market's failed order must not stop the others
                    bets = books.get(cid, [])
                    (side, held), orders = position(bets), open_orders(bets)
                    side = side if held >= 0.5 else None
                    if side and tick - tended.get(cid, 0) >= TEND_EVERY:
                        tended[cid] = tick
                        if tend(cid, side, held, orders, x, p, w["close"], live):
                            tended[cid] = tick if live else end  # paper: say it once
                            dirty.add(cid)
                    elif not side and live and outdated(orders, x):  # real money moved past an unfilled bid of ours
                        for b in outdated(orders, x):
                            cancel(b)
                        dirty.add(cid)
                    out = want(p, x, side)
                    if not out:
                        streak.pop(cid, None)
                        continue
                    streak[cid] = streak.get(cid, 0) + 1
                    recent = max([last.get(cid, 0)] + [b["createdTime"] / 1000 for b in bets])
                    hours = (w["close"] - tick * 1000) / 3.6e6
                    if streak[cid] < CONFIRM or tick - recent < COOLDOWN or not MIN_HOURS <= hours <= bot.EXT_MAX_HOURS:
                        continue
                    m = {"id": cid, "question": w["q"], "probability": p, "closeTime": w["close"]}
                    s = signal(m, blend(x, p, W_EXTERNAL), "tracker", f"{w['src']} at {x:.0%}: {w['title']}", x)
                    room = CAPS["tracker"] - held * (p if out == "YES" else 1 - p)  # top up only to the cap
                    pl = plan(s, balance, CAPS | {"tracker": int(max(0, room))})
                    if not pl or pl["stake"] > budget:
                        continue
                    last[cid] = tick
                    bot.log_signals(bot.FAST_LOG, [s])
                    print(f"[tracker{' OFF' if off else ''}] {pl['outcome']} M${pl['stake']} limit {pl['limit']:.0%} "
                          f"mkt {p:.0%} {w['src']} {x:.0%} | {w['q']}")
                    if live and not off and place(pl) is not None:
                        budget -= pl["stake"]
                        trades += 1
                        dirty.add(cid)
                except Exception as e:
                    last[cid] = tick  # back off this market for a while
                    print(f"  {cid}: {str(e)[:120]}")
            if uid and dirty:
                mine |= dirty
                books.update(book(uid, sorted(dirty)))
        except Exception as e:
            print(f"  tick failed: {str(e)[:120]}")
        time.sleep(max(0, every - (time.time() - tick)))
    print(f"Done: {trades} trades, budget left M${budget:.0f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace", line_buffering=True)
    main()
