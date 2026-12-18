"""Extract observed team tendencies from the completed practice 8 hand history.

This is descriptive: hidden cards and counterfactual outcomes are never inferred.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hands-269048db-2496-4520-a286-5619ab124128.jsonl.gz"
DEST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "practice8_profiles.json"


def pct(num: float, den: float) -> float:
    return num / den if den else 0.0


counts: dict[str, Counter] = defaultdict(Counter)
bet_sizes: dict[str, list[float]] = defaultdict(list)
tables = 0
hands = 0
hero_scores: list[float] = []
hero_places: Counter = Counter()
automatic = 0

with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
    header = json.loads(next(stream))
    hero_id = header["you"]
    names = {item["entry_id"]: item["team_name"] for item in header["entries"]}
    while True:
        public_line = next(stream, None)
        if public_line is None:
            break
        private_line = next(stream, None)
        if private_line is None:
            raise ValueError("Unpaired table record")
        table = json.loads(public_line)
        private = json.loads(private_line)["you"]
        tables += 1
        automatic += len(private.get("automatic", []))
        seats = table["seats"]
        if hero_id not in seats:
            raise ValueError(f"Missing hero on table {tables}")
        hero_seat = seats.index(hero_id)
        for hand in table["hands"]:
            hands += 1
            stacks_before = hand["stacks_before"]
            active = {seat for seat, stack in enumerate(stacks_before) if stack > 0}
            for seat in active:
                player = seats[seat]
                stats = counts[player]
                stats["dealt"] += 1
                stats["points_sum"] += hand["equity_after"][seat] - hand["equity_before"][seat]

            street = "preflop"
            board_events = 0
            street_bets: dict[int, float] = defaultdict(float)
            pot = 0.0
            first_pre_action: set[int] = set()
            vpip: set[int] = set()
            pfr: set[int] = set()
            post_seen: set[int] = set()
            post_bet_hands: set[int] = set()
            post_call_hands: set[int] = set()
            prior_voluntary = False
            prior_raise = False
            last_bet_fraction = 0.0
            for event in hand["events"]:
                kind = event["kind"]
                seat = event.get("seat")
                amount = float(event.get("amount") or 0)
                if kind == "board":
                    board_events += 1
                    if board_events in (2, 4, 6):
                        street = {2: "flop", 4: "turn", 6: "river"}[board_events]
                        street_bets = defaultdict(float)
                        last_bet_fraction = 0.0
                    continue
                if kind in ("ante", "blind"):
                    pot += amount
                    if kind == "blind":
                        street_bets[seat] += amount
                    continue
                if seat not in active or kind not in ("raise", "call", "fold", "check"):
                    continue

                stats = counts[seats[seat]]
                if street == "preflop":
                    if seat not in first_pre_action:
                        first_pre_action.add(seat)
                        stats["pre_decision"] += 1
                        if not prior_voluntary:
                            stats["first_in"] += 1
                            stats["first_in_raise"] += kind == "raise"
                            stats["first_in_limp"] += kind == "call"
                            if stacks_before[seat] / max(1, hand["blinds"][1]) <= 10:
                                stats["short_first_in"] += 1
                                stats["short_first_in_raise"] += kind == "raise"
                        elif prior_raise:
                            stats["faced_raise"] += 1
                            stats["faced_raise_call"] += kind == "call"
                            stats["faced_raise_reraise"] += kind == "raise"
                    if kind in ("raise", "call"):
                        vpip.add(seat)
                        prior_voluntary = True
                    if kind == "raise":
                        pfr.add(seat)
                        prior_raise = True
                else:
                    post_seen.add(seat)
                    facing = max(street_bets.values(), default=0.0) > street_bets[seat]
                    if facing:
                        stats["post_faced"] += 1
                        stats[f"post_faced_{kind}"] += 1
                        if last_bet_fraction >= 0.55:
                            stats["post_faced_large"] += 1
                            stats["post_faced_large_call"] += kind == "call"
                    elif kind in ("check", "raise"):
                        stats["post_unfaced"] += 1
                        stats[f"post_unfaced_{kind}"] += 1
                    if kind == "raise":
                        post_bet_hands.add(seat)
                        prior_max = max(street_bets.values(), default=0.0)
                        fraction = max(0.0, amount - prior_max) / max(1.0, pot)
                        last_bet_fraction = fraction
                        if prior_max == 0 and len(bet_sizes[seats[seat]]) < 20000:
                            bet_sizes[seats[seat]].append(fraction)
                    if kind == "call":
                        post_call_hands.add(seat)
                if kind == "raise":
                    pot += max(0.0, amount - street_bets[seat])
                    street_bets[seat] = amount
                elif kind == "call":
                    pot += amount
                    street_bets[seat] += amount

            for seat in active:
                stats = counts[seats[seat]]
                stats["vpip"] += seat in vpip
                stats["pfr"] += seat in pfr
                stats["post_seen"] += seat in post_seen
                stats["post_bet_hands"] += seat in post_bet_hands
                stats["post_call_hands"] += seat in post_call_hands
        hero_scores.append(table["hands"][-1]["equity_after"][hero_seat])
        finish_order = sorted(range(len(seats)), key=lambda s: (table["hands"][-1]["stacks_after"][s], s), reverse=True)
        hero_places[finish_order.index(hero_seat) + 1] += 1
        if tables % 1000 == 0:
            print(f"processed {tables} tables", flush=True)

profiles = []
for entry_id, stat in counts.items():
    profile = {
        "entry_id": entry_id,
        "team_name": names.get(entry_id, entry_id),
        "dealt": stat["dealt"],
        "points_per_hand": pct(stat["points_sum"], stat["dealt"]),
        "vpip": pct(stat["vpip"], stat["dealt"]),
        "pfr": pct(stat["pfr"], stat["dealt"]),
        "open": pct(stat["first_in_raise"], stat["first_in"]),
        "limp": pct(stat["first_in_limp"], stat["first_in"]),
        "short_open": pct(stat["short_first_in_raise"], stat["short_first_in"]),
        "call_raise": pct(stat["faced_raise_call"], stat["faced_raise"]),
        "reraise": pct(stat["faced_raise_reraise"], stat["faced_raise"]),
        "post_bet": pct(stat["post_bet_hands"], stat["post_seen"]),
        "post_call": pct(stat["post_call_hands"], stat["post_seen"]),
        "post_call_facing": pct(stat["post_faced_call"], stat["post_faced"]),
        "post_raise_facing": pct(stat["post_faced_raise"], stat["post_faced"]),
        "post_fold_facing": pct(stat["post_faced_fold"], stat["post_faced"]),
        "post_call_large": pct(stat["post_faced_large_call"], stat["post_faced_large"]),
        "bet_fraction_median": statistics.median(bet_sizes[entry_id]) if bet_sizes[entry_id] else None,
        "counts": {key: value for key, value in stat.items() if key not in ("points_sum",)},
    }
    profiles.append(profile)

output = {
    "source": SOURCE.name,
    "tables": tables,
    "hands": hands,
    "automatic": automatic,
    "hero_id": hero_id,
    "hero_avg_points": statistics.mean(hero_scores),
    "hero_places_by_final_stack": dict(hero_places),
    "profiles": profiles,
}
DEST.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(f"Wrote {DEST}; tables={tables}; hands={hands}; players={len(profiles)}")
print(f"Hero average points={output['hero_avg_points']:.4f}; automatic actions={automatic}")
