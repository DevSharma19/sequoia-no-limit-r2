"""Measure preflop opening quality and candidate cutoffs on recorded hands only."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bots" / "R2-Loose-5"))
import verify_policy as policy

agent = policy.agent
INPUT = Path(__file__).resolve().parents[1] / "data" / "hands-first-1000.jsonl.gz"
CANDIDATES = (0.48, 0.49, 0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60)
for target in CANDIDATES:
    for opponents in range(1, 8):
        agent.PREFLOP_CUTOFFS[(round(target, 8), opponents)] = agent._calculate_preflop_equity_cutoff(target, opponents)


def position(hero, button, sb, bb, active, n):
    if hero == button:
        return "BTN"
    if hero == sb:
        return "SB"
    if hero == bb:
        return "BB"
    other = active - {button, sb, bb}
    ordered = sorted(other, key=lambda seat: (seat - ((bb + 1) % n)) % n)
    rank = ordered.index(hero)
    if rank < max(1, len(ordered) // 2):
        return "early"
    if rank == len(ordered) - 1:
        return "late"
    return "middle"


groups = defaultdict(Counter)
rates = defaultdict(Counter)
with gzip.open(INPUT, "rt", encoding="utf-8") as f:
    header = json.loads(next(f))
    own = header["you"]
    for table_line in f:
        table = json.loads(table_line)
        private_line = next(f, None)
        if private_line is None:
            break
        private = json.loads(private_line)["you"]
        if own not in table["seats"]:
            continue
        seat = table["seats"].index(own)
        for hand in table["hands"]:
            idx = hand["hand"] - 1
            cards = private["cards"][idx] if idx < len(private["cards"]) else []
            if len(cards) != 3:
                continue
            stacks = hand["stacks_before"]
            active = {s for s, stack in enumerate(stacks) if stack > 0}
            field = len(active)
            if field < 6:
                continue
            first = None
            prefix = []
            for event in hand["events"]:
                if event["kind"] == "board":
                    break
                if event.get("seat") == seat and event["kind"] in ("fold", "check", "call", "raise"):
                    first = event
                    break
                prefix.append(event)
            if first is None or any(e["kind"] in ("call", "raise") for e in prefix):
                continue
            blind_events = sorted((e for e in hand["events"] if e["kind"] == "blind"), key=lambda e: e.get("amount", 0))
            sb = blind_events[0]["seat"] if blind_events else -1
            bb = blind_events[-1]["seat"] if len(blind_events) > 1 else -1
            pos = position(seat, hand["button"], sb, bb, active, len(table["seats"]))
            active_at_action = active - {e["seat"] for e in prefix if e["kind"] == "fold"}
            opponents = max(1, len(active_at_action) - 1)
            equity = agent.preflop_equity(tuple(cards), opponents)
            percentile = agent._frequency_at_equity(equity, opponents)
            stack_bb = stacks[seat] / max(1, hand["blinds"][1])
            deep = stack_bb > 10
            opened = first["kind"] == "raise"
            points = hand["equity_after"][seat] - hand["equity_before"][seat]
            band = "top20" if percentile <= .20 else "20-30" if percentile <= .30 else "30-40" if percentile <= .40 else "40-50" if percentile <= .50 else "50+"
            for depth in ("all", "deep" if deep else "short"):
                key = (depth, pos, band, "opened" if opened else "not_opened")
                groups[key]["n"] += 1
                groups[key]["points"] += points
                rates[(depth, pos)]["opportunities"] += 1
                rates[(depth, pos)]["opened"] += opened
                for target in CANDIDATES:
                    rates[(depth, pos)][f"target_{target:.2f}"] += equity >= agent.preflop_equity_cutoff(target, opponents)


print("RECORDED 6-8 PLAYER FIRST-IN OPPORTUNITIES: target cutoff classifications")
for depth in ("all", "deep", "short"):
    for pos in ("early", "middle", "late", "BTN", "SB"):
        c = rates[(depth, pos)]
        n = c["opportunities"]
        if n < 50:
            continue
        values = " ".join(f"{target:.2f}:{100*c[f'target_{target:.2f}']/n:.1f}%" for target in (0.48,0.50,0.51,0.52,0.53,0.54,0.55,0.56,0.58))
        print(f"{depth:5s} {pos:6s} n={n:5d} actual={100*c['opened']/n:5.1f}% {values}")
print("POINTS BY EQUITY PERCENTILE FOR DEEP FIRST-IN OPENS")
for pos in ("early", "middle", "late", "BTN", "SB"):
    for band in ("top20", "20-30", "30-40", "40-50", "50+"):
        c = groups[("deep", pos, band, "opened")]
        if c["n"] >= 20:
            print(f"{pos:6s} {band:6s} opened={c['n']:5d} points/table={c['points']/1000:+7.3f} points/hand={c['points']/c['n']:+7.3f}")
