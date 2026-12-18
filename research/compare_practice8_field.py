"""Compare logged R2-Loose-6 decisions with opponents in practice 8."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

INPUT = Path(__file__).resolve().parent / "hands-269048db-2496-4520-a286-5619ab124128.jsonl.gz"


def add(bucket, key, delta):
    bucket[key]["hands"] += 1
    bucket[key]["points"] += delta


def fmt(bucket, key):
    v = bucket[key]
    return f"n={v['hands']:6d} pts/table={v['points']/10000:+7.3f} pts/hand={v['points']/max(1,v['hands']):+7.3f}"


def label(seat, button, sb, bb, active, n):
    if seat == button and seat == sb:
        return "HU_SB"
    if seat == button:
        return "BTN"
    if seat == sb:
        return "SB"
    if seat == bb:
        return "BB"
    others = active - {button, sb, bb}
    order = sorted(others, key=lambda s: (s - ((bb + 1) % n)) % n)
    rank = order.index(seat)
    if rank < max(1, len(order) // 2):
        return "early"
    if rank == len(order) - 1:
        return "late"
    return "middle"


position = defaultdict(Counter)
line = defaultdict(Counter)
first_in = defaultdict(Counter)
repeated_calls = defaultdict(Counter)
shoves = defaultdict(Counter)
call_stage = defaultdict(Counter)
call_large = defaultdict(Counter)

with gzip.open(INPUT, "rt", encoding="utf-8") as f:
    header = json.loads(next(f))
    own_id = header["you"]
    for table_line in f:
        table = json.loads(table_line)
        privline = next(f, None)
        if privline is None:
            break
        private = json.loads(privline)["you"]
        if own_id not in table["seats"]:
            continue
        own = table["seats"].index(own_id)
        for h in table["hands"]:
            before = h["stacks_before"]
            active = {s for s, stack in enumerate(before) if stack > 0}
            if not active:
                continue
            field = len(active)
            bbsize = max(1, h["blinds"][1])
            blinds = sorted((e for e in h["events"] if e["kind"] == "blind"), key=lambda e: e.get("amount", 0))
            sb = blinds[0]["seat"] if blinds else -1
            bb = blinds[-1]["seat"] if len(blinds) > 1 else -1
            seat_position = {seat: label(seat, h["button"], sb, bb, active, len(table["seats"])) for seat in active}
            stage = "early" if field >= 6 else "bubble" if field >= 4 else "late"
            board_events = 0
            street = "preflop"
            street_bets = defaultdict(float)
            pot = 0.0
            last_wager = None
            own_raised_this_street = {seat: False for seat in active}
            first_action_seen = set()
            prior_voluntary = False
            pre_raise = set()
            pre_call = set()
            post_raise = set()
            post_call = defaultdict(list)
            post_fold = set()
            pre_open_shove = set()
            pre_facing_shove = set()

            for e in h["events"]:
                kind = e["kind"]
                actor = e.get("seat")
                amount = float(e.get("amount") or 0)
                if kind == "board":
                    board_events += 1
                    if board_events in (2, 4, 6):
                        street = {2: "flop", 4: "turn", 6: "river"}[board_events]
                        street_bets = defaultdict(float)
                        own_raised_this_street = {seat: False for seat in active}
                        last_wager = None
                    continue
                if kind == "ante":
                    pot += amount
                    continue
                if kind == "blind":
                    pot += amount
                    street_bets[actor] += amount
                    continue
                if kind in ("fold", "check", "call", "raise") and street == "preflop" and actor in active and actor not in first_action_seen:
                    first_action_seen.add(actor)
                    if not prior_voluntary:
                        key = ("hero" if actor == own else "field", stage, seat_position[actor])
                        first_in[key]["opportunities"] += 1
                        first_in[key]["opens"] += kind == "raise"
                if kind == "fold":
                    if street != "preflop":
                        post_fold.add(actor)
                    continue
                if kind == "raise":
                    old_max = max(street_bets.values(), default=0.0)
                    prior_bet = street_bets[actor]
                    increment = max(0.0, amount - old_max)
                    fraction = increment / max(1.0, pot)
                    last_wager = (actor, fraction, own_raised_this_street.get(actor, False))
                    # The third field above describes the actor; for callers, compare
                    # their own earlier street bet with the latest aggressor.
                    pot += max(0.0, amount - prior_bet)
                    street_bets[actor] = amount
                    if street == "preflop":
                        pre_raise.add(actor)
                        if amount >= before[actor] - 1:
                            (pre_facing_shove if prior_voluntary else pre_open_shove).add(actor)
                        prior_voluntary = True
                    else:
                        post_raise.add(actor)
                        own_raised_this_street[actor] = True
                    continue
                if kind == "call":
                    if street == "preflop":
                        pre_call.add(actor)
                        prior_voluntary = True
                    else:
                        fraction = last_wager[1] if last_wager else None
                        raised_own = bool(last_wager and last_wager[0] != actor and own_raised_this_street.get(actor, False))
                        post_call[actor].append((street, fraction, raised_own))
                    pot += amount
                    street_bets[actor] += amount

            showdown = {e.get("seat") for e in h["events"] if e["kind"] == "show"}
            winners = {e.get("seat") for e in h["events"] if e["kind"] == "win"}
            for seat in active:
                delta = float(h["equity_after"][seat] - h["equity_before"][seat])
                side = "hero" if seat == own else "field"
                pos = seat_position[seat]
                add(position, (side, pos), delta)
                add(position, (side, stage, pos), delta)
                calls = post_call[seat]
                has_raise = seat in post_raise
                if calls:
                    action_line = "bet_and_call" if has_raise else "call_only"
                elif has_raise:
                    action_line = "bet_no_call"
                else:
                    action_line = "no_bet_call"
                add(line, (side, action_line), delta)
                add(line, (side, stage, action_line), delta)
                if calls:
                    add(repeated_calls, (side, min(3, len(calls))), delta)
                    if seat in post_fold:
                        add(repeated_calls, (side, "call_then_fold"), delta)
                    if seat in showdown:
                        add(repeated_calls, (side, "call_showdown"), delta)
                    for call_street, fraction, raised_own in calls:
                        add(call_stage, (side, call_street), delta)
                        if fraction is not None:
                            add(call_large, (side, "large" if fraction >= 0.55 else "small"), delta)
                        if raised_own:
                            add(call_large, (side, "raised_own"), delta)
                stack_bb = before[seat] / bbsize
                for label_shove, seat_set in (("open", pre_open_shove), ("facing", pre_facing_shove)):
                    if seat in seat_set:
                        band = ">10bb" if stack_bb > 10 else "<=10bb"
                        add(shoves, (side, label_shove, band), delta)

print("POSITION: hero vs field points per hand")
for pos in ("early", "middle", "late", "BTN", "SB", "BB", "HU_SB"):
    print(f"{pos:8s} hero {fmt(position,('hero',pos))} | field {fmt(position,('field',pos))}")
print("LINES: hero vs field points per hand")
for action_line in ("call_only", "bet_and_call", "bet_no_call", "no_bet_call"):
    print(f"{action_line:14s} hero {fmt(line,('hero',action_line))} | field {fmt(line,('field',action_line))}")
print("FIRST-IN OPENS 6+ PLAYERS")
for pos in ("early", "middle", "late", "BTN", "SB", "BB"):
    for side in ("hero", "field"):
        c = Counter()
        for stage in ("early",):
            c.update(first_in[(side,stage,pos)])
        print(f"{pos:8s} {side:5s} opens={c['opens']:6d}/{c['opportunities']:6d} rate={100*c['opens']/max(1,c['opportunities']):5.1f}%")
print("REPEATED POSTFLOP CALLS: hero vs field")
for count in (1,2,3,"call_then_fold","call_showdown"):
    print(f"{str(count):15s} hero {fmt(repeated_calls,('hero',count))} | field {fmt(repeated_calls,('field',count))}")
print("POSTFLOP CALL STREET: event-level; repeated hands counted")
for street in ("flop", "turn", "river"):
    print(f"{street:8s} hero {fmt(call_stage,('hero',street))} | field {fmt(call_stage,('field',street))}")
print("POSTFLOP WAGER SIZES: event-level")
for band in ("small", "large", "raised_own"):
    print(f"{band:10s} hero {fmt(call_large,('hero',band))} | field {fmt(call_large,('field',band))}")
print("PREFLOP SHOVES: first raise all-in")
for label_shove in ("open", "facing"):
    for band in (">10bb", "<=10bb"):
        print(f"{label_shove:6s} {band:6s} hero {fmt(shoves,('hero',label_shove,band))} | field {fmt(shoves,('field',label_shove,band))}")
