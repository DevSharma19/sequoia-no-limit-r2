"""Audit recorded short-stack first-in actions and actual shove fold-through rates."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bots" / "R2-Loose-5"))
import verify_policy as policy

agent = policy.agent
INPUT = Path(__file__).resolve().parents[1] / "data" / "hands-first-1000.jsonl.gz"
first_in = defaultdict(Counter)
shoves = defaultdict(Counter)
hero_premium = defaultdict(Counter)

with gzip.open(INPUT, "rt", encoding="utf-8") as stream:
    header = json.loads(next(stream))
    own = header["you"]
    for table_line in stream:
        table = json.loads(table_line)
        private_line = next(stream, None)
        if private_line is None:
            break
        private = json.loads(private_line)["you"]
        if own not in table["seats"]:
            continue
        own_seat = table["seats"].index(own)
        for hand in table["hands"]:
            active = {seat for seat, stack in enumerate(hand["stacks_before"]) if stack > 0}
            field = len(active)
            if field < 2:
                continue
            bb = max(1, hand["blinds"][1])
            prior_voluntary = False
            first_acted = set()
            preflop = []
            for event in hand["events"]:
                if event["kind"] == "board":
                    break
                preflop.append(event)
            for index, event in enumerate(preflop):
                kind = event["kind"]
                seat = event.get("seat")
                if seat not in active or kind not in ("fold", "check", "call", "raise"):
                    continue
                if seat not in first_acted:
                    first_acted.add(seat)
                    stack_bb = hand["stacks_before"][seat] / bb
                    if not prior_voluntary and stack_bb <= 10:
                        side = "hero" if seat == own_seat else "field"
                        key = (side, field)
                        first_in[key]["n"] += 1
                        first_in[key]["opens"] += kind == "raise"
                        first_in[key]["folds"] += kind == "fold"
                        points = hand["equity_after"][seat] - hand["equity_before"][seat]
                        first_in[key]["points"] += points
                        if kind == "raise":
                            first_in[key]["open_points"] += points
                        if side == "hero":
                            idx = hand["hand"] - 1
                            cards = private["cards"][idx] if idx < len(private["cards"]) else []
                            if len(cards) == 3:
                                remaining = active - {e["seat"] for e in preflop[:index] if e["kind"] == "fold"}
                                opponents = max(1, len(remaining) - 1)
                                eq = agent.preflop_equity(tuple(cards), opponents)
                                pct = agent._frequency_at_equity(eq, opponents)
                                if pct <= 0.20:
                                    hero_premium[field]["n"] += 1
                                    hero_premium[field]["opens"] += kind == "raise"
                                    hero_premium[field]["folds"] += kind == "fold"
                                    hero_premium[field]["points"] += points
                if kind == "raise" and not prior_voluntary:
                    stack_bb = hand["stacks_before"][seat] / bb
                    if stack_bb <= 10 and event.get("amount", 0) >= hand["stacks_before"][seat] - 1:
                        side = "hero" if seat == own_seat else "field"
                        key = (side, field)
                        shoves[key]["n"] += 1
                        calls_after = sum(e["kind"] == "call" and e.get("seat") != seat for e in preflop[index + 1:])
                        shoves[key]["uncalled"] += calls_after == 0
                        shoves[key]["calls"] += calls_after
                        shoves[key]["points"] += hand["equity_after"][seat] - hand["equity_before"][seat]
                if kind in ("call", "raise"):
                    prior_voluntary = True

print("FIRST-IN SHORT STACK <=10BB")
for field in (8, 7, 6, 5, 4, 3, 2):
    for side in ("hero", "field"):
        c = first_in[(side, field)]
        print(f"{side:5s} {field}p n={c['n']:5d} opens={c['opens']:4d} rate={100*c['opens']/max(1,c['n']):5.1f}% folds={c['folds']:5d} points/hand={c['points']/max(1,c['n']):+.3f} open_points/hand={c['open_points']/max(1,c['opens']):+.3f}")
print("HERO TOP 20% HANDS, FIRST-IN <=10BB")
for field in (8, 7, 6, 5, 4, 3, 2):
    c = hero_premium[field]
    print(f"{field}p n={c['n']:4d} opens={c['opens']:4d} folds={c['folds']:4d} points/hand={c['points']/max(1,c['n']):+.3f}")
print("FIRST-IN OPEN SHOVE <=10BB")
for field in (8, 7, 6, 5, 4, 3, 2):
    for side in ("hero", "field"):
        c = shoves[(side, field)]
        print(f"{side:5s} {field}p n={c['n']:5d} uncalled={c['uncalled']:5d} fold-through={100*c['uncalled']/max(1,c['n']):5.1f}% points/hand={c['points']/max(1,c['n']):+.3f}")
