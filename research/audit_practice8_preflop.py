"""Audit first-in opening decisions from the full practice 8 hand history."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "hands-269048db-2496-4520-a286-5619ab124128.jsonl.gz"
stats = defaultdict(Counter)


def depth_band(bb: float) -> str:
    if bb <= 5:
        return "<=5"
    if bb <= 10:
        return "5-10"
    if bb <= 15:
        return "10-15"
    return ">15"


with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
    hero_id = json.loads(next(stream))["you"]
    for public_line in stream:
        table = json.loads(public_line)
        next(stream)
        seats = table["seats"]
        hero = seats.index(hero_id)
        for hand in table["hands"]:
            stacks = hand["stacks_before"]
            active = {seat for seat, stack in enumerate(stacks) if stack > 0}
            field = len(active)
            bb = max(1, hand["blinds"][1])
            blind_events = sorted(
                (e for e in hand["events"] if e["kind"] == "blind"),
                key=lambda e: e["amount"],
            )
            sb = blind_events[0]["seat"] if blind_events else -1
            bb_seat = blind_events[-1]["seat"] if len(blind_events) > 1 else -1
            prior_voluntary = False
            first_seen = set()
            for event in hand["events"]:
                kind = event["kind"]
                if kind == "board":
                    break
                seat = event.get("seat")
                if seat not in active or kind not in ("fold", "check", "call", "raise"):
                    continue
                if seat not in first_seen:
                    first_seen.add(seat)
                    if not prior_voluntary:
                        side = "hero" if seat == hero else "field"
                        depth = depth_band(stacks[seat] / bb)
                        pos = "HU_SB" if field == 2 and seat == sb else "SB" if seat == sb else "BB" if seat == bb_seat else "other"
                        points = hand["equity_after"][seat] - hand["equity_before"][seat]
                        for key in ((side, field, depth), (side, pos, depth), (side, field, "all")):
                            item = stats[key]
                            item["n"] += 1
                            item[kind] += 1
                            item["points"] += points
                            item[f"{kind}_points"] += points
                if kind in ("call", "raise"):
                    prior_voluntary = True

print("FIRST-IN BY FIELD AND DEPTH (hero vs field)")
for field in (8, 7, 6, 5, 4, 3, 2):
    for depth in ("<=5", "5-10", "10-15", ">15", "all"):
        for side in ("hero", "field"):
            item = stats[(side, field, depth)]
            if item["n"]:
                print(f"{side:5} {field}p {depth:5} n={item['n']:7} raise={item['raise']/item['n']:.3f} call={item['call']/item['n']:.3f} points/hand={item['points']/item['n']:+.3f} raise_points={item['raise_points']/max(1,item['raise']):+.3f}")
print("FIRST-IN BY BLIND AND DEPTH")
for pos in ("SB", "BB", "HU_SB"):
    for depth in ("<=5", "5-10", "10-15", ">15"):
        for side in ("hero", "field"):
            item = stats[(side, pos, depth)]
            if item["n"]:
                print(f"{side:5} {pos:5} {depth:5} n={item['n']:7} raise={item['raise']/item['n']:.3f} call={item['call']/item['n']:.3f} points/hand={item['points']/item['n']:+.3f}")
