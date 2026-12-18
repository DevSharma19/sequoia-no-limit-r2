"""Summarize the supplied gzipped tournament history; this does not run simulations."""

import collections
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import verify_policy as policy


PATH = Path(__file__).resolve().parents[2] / "data" / "hands-first-1000.jsonl.gz"
agent = policy.agent
PRE = {"blind", "ante", "fold", "check", "call", "raise"}
stats = collections.Counter()
by_position = collections.defaultdict(collections.Counter)
by_stage = collections.defaultdict(collections.Counter)
by_hand = collections.defaultdict(collections.Counter)
leaks = []
examples = []
own_tables = 0
team_name = None


def position_name(seat, button, active, events, n):
    blind_events = [e for e in events if e["kind"] == "blind"]
    by_amount = sorted(blind_events, key=lambda e: e.get("amount", 0))
    small_blind = by_amount[0]["seat"] if by_amount else None
    big_blind = by_amount[-1]["seat"] if len(by_amount) > 1 else None
    if seat == button and len(active) == 2:
        return "SB/button"
    if seat == button:
        return "BTN"
    if seat == small_blind:
        return "SB"
    if seat == big_blind:
        return "BB"
    others = active - {button, small_blind, big_blind}
    ordered = sorted(others, key=lambda s: (s - ((big_blind + 1) % n)) % n)
    index = ordered.index(seat)
    if index == 0:
        return "early"
    if index == len(ordered) - 1:
        return "late"
    return "middle"


def equity_at(cards, opponents):
    try:
        return agent.preflop_equity(tuple(cards), opponents)
    except (KeyError, ValueError, IndexError):
        return None


def inspect_table(table, private, own_id):
    global own_tables
    seats = table["seats"]
    if own_id not in seats:
        return
    own_tables += 1
    seat = seats.index(own_id)
    n = len(seats)
    private_cards = private.get("cards", [])
    automatic_hands = {e.get("hand") for e in private.get("automatic", [])}
    private_discards = collections.defaultdict(list)
    for e in private.get("private_events", []):
        if e.get("kind") in ("kept", "discarded"):
            private_discards[e.get("hand")].append(e)

    for hand in table.get("hands", []):
        hand_no = hand["hand"]
        idx = hand_no - 1
        cards = private_cards[idx] if idx < len(private_cards) else []
        if not cards:
            continue
        stats["dealt"] += 1
        stacks_before = hand.get("stacks_before", [])
        stacks_after = hand.get("stacks_after", [])
        active_before = {i for i, stack in enumerate(stacks_before) if stack > 0}
        if seat not in active_before:
            continue
        pos = position_name(seat, hand["button"], active_before, hand["events"], n)
        pos_stats = by_position[pos]
        pos_stats["dealt"] += 1
        if hand_no in automatic_hands:
            stats["automatic"] += 1

        events = hand.get("events", [])
        preflop = []
        postflop = []
        seen_board = False
        for event in events:
            if event["kind"] == "board":
                seen_board = True
            (postflop if seen_board else preflop).append(event)
        my_pre = [e for e in preflop if e.get("seat") == seat and e["kind"] in ("fold", "check", "call", "raise")]
        my_post = [e for e in postflop if e.get("seat") == seat and e["kind"] in ("fold", "check", "call", "raise")]
        vpip = any(e["kind"] == "raise" or (e["kind"] == "call" and e.get("amount", 0) > 0) for e in my_pre)
        pfr = any(e["kind"] == "raise" for e in my_pre)
        folded_pre = any(e["kind"] == "fold" for e in my_pre)
        stats["vpip"] += vpip
        stats["pfr"] += pfr
        stats["preflop_fold"] += folded_pre
        pos_stats["vpip"] += vpip
        pos_stats["pfr"] += pfr
        pos_stats["preflop_fold"] += folded_pre
        pos_stats["raises"] += sum(e["kind"] == "raise" for e in my_pre)
        pos_stats["calls"] += sum(e["kind"] == "call" and e.get("amount", 0) > 0 for e in my_pre)
        for event in my_post:
            by_stage[event["kind"]]["actions"] += 1
            by_position[pos]["post_" + event["kind"]] += 1
        stats["postflop_actions"] += len(my_post)
        stats["postflop_calls"] += sum(e["kind"] == "call" for e in my_post)
        stats["postflop_raises"] += sum(e["kind"] == "raise" for e in my_post)
        stats["showdowns"] += any(e.get("seat") == seat and e["kind"] == "show" for e in events)
        stats["wins"] += any(e.get("seat") == seat and e["kind"] == "win" for e in events)
        if seat < len(stacks_after):
            delta = stacks_after[seat] - stacks_before[seat]
            stats["net_chips"] += delta
            pos_stats["net_chips"] += delta
            by_stage["vpip" if vpip else "no_vpip"]["net_chips"] += delta

        # Check what the current R2-Loose-5 thresholds imply at our first action.
        if my_pre:
            first = next((e for e in my_pre if e["kind"] != "check" or e.get("amount", 0)), my_pre[0])
            event_index = preflop.index(first)
            prefix = preflop[:event_index]
            active = set(active_before)
            for event in prefix:
                if event["kind"] == "fold":
                    active.discard(event["seat"])
            opponents = max(1, len(active - {seat}))
            raises_before = sum(e["kind"] == "raise" for e in prefix)
            unopened = not any(e["kind"] in ("call", "raise") for e in prefix)
            eq = equity_at(cards, opponents)
            if eq is not None:
                if unopened:
                    sample_state = SimpleNamespace(players_remaining=len(active), seat=seat, button=hand["button"])
                    target = agent.open_equity_target(sample_state)
                    threshold = agent.preflop_equity_cutoff(target, opponents)
                    expected_open = eq >= threshold
                    stats["unopened_opportunities"] += 1
                    stats["unopened_raises"] += first["kind"] == "raise"
                    stats["unopened_fold_when_open"] += first["kind"] == "fold" and expected_open
                    stats["unopened_limp"] += first["kind"] == "call"
                    stats["unopened_below_cutoff_raise"] += first["kind"] == "raise" and not expected_open
                    by_position[pos]["unopened"] += 1
                    by_position[pos]["unopened_raise"] += first["kind"] == "raise"
                    if first["kind"] == "fold" and expected_open:
                        leaks.append((eq, threshold, pos, cards, hand_no, "folded above open cutoff"))
                    elif first["kind"] == "raise" and not expected_open:
                        leaks.append((eq, threshold, pos, cards, hand_no, "raised below open cutoff"))
                by_hand["AA" if cards[0][0] == cards[1][0] == "A" else "pair" if len({c[0] for c in cards}) < 3 else "unpaired"]["hands"] += 1

        if private_discards.get(hand_no):
            stats["discarded_hands"] += 1
            discarded = next((e.get("cards", []) for e in private_discards[hand_no] if e["kind"] == "discarded"), [])
            kept = next((e.get("cards", []) for e in private_discards[hand_no] if e["kind"] == "kept"), [])
            if discarded and kept:
                examples.append((pos, hand_no, cards, kept, discarded, [e for e in events if e["kind"] == "board"], bool(vpip), stats["net_chips"]))


with gzip.open(PATH, "rt", encoding="utf-8") as source:
    header = json.loads(next(source))
    own_id = header["you"]
    team_name = next((e["team_name"] for e in header["entries"] if e["entry_id"] == own_id), "unknown")
    for table_line in source:
        table = json.loads(table_line)
        private_line = next(source, None)
        if private_line is None:
            break
        private = json.loads(private_line).get("you", {})
        inspect_table(table, private, own_id)

print(f"Team={team_name}; own tables={own_tables}; hands dealt={stats['dealt']}; automatic decisions={stats['automatic']}")
dealt = max(1, stats["dealt"])
print(f"VPIP={100*stats['vpip']/dealt:.2f}% ({stats['vpip']}/{dealt}); PFR={100*stats['pfr']/dealt:.2f}% ({stats['pfr']}/{dealt}); preflop folds={stats['preflop_fold']}; net chips={stats['net_chips']}")
print(f"Postflop calls={stats['postflop_calls']}; raises={stats['postflop_raises']}; showdowns={stats['showdowns']}; wins={stats['wins']}; discards logged={stats['discarded_hands']}")
print(f"Unopened first actions={stats['unopened_opportunities']}; raises={stats['unopened_raises']}; folds above current cutoff={stats['unopened_fold_when_open']}; limps={stats['unopened_limp']}; raises below cutoff={stats['unopened_below_cutoff_raise']}")
for pos, c in sorted(by_position.items()):
    n = max(1, c["dealt"])
    print(f"{pos:6s} n={c['dealt']:5d} VPIP={100*c['vpip']/n:5.1f}% PFR={100*c['pfr']/n:5.1f}% open={c['unopened_raise']}/{c['unopened']} net={c['net_chips']:8.1f} post calls/raises={c['post_call']}/{c['post_raise']}")
print("threshold mismatches:", len(leaks))
for item in sorted(leaks, key=lambda x: x[0]-x[1], reverse=True)[:20]:
    print("  ",item)
