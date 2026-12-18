"""Analyze the supplied R2-Loose-5 hand histories without running games."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

INPUT = Path(__file__).resolve().parents[1] / "data" / "hands-first-1000.jsonl.gz"


class Group:
    def __init__(self):
        self.n = 0
        self.points = 0.0
        self.chips = 0.0
        self.showdowns = 0
        self.wins = 0

    def add(self, points, chips, showdown, win):
        self.n += 1
        self.points += points
        self.chips += chips
        self.showdowns += bool(showdown)
        self.wins += bool(win)


groups = defaultdict(Group)
counts = Counter()
first_in = defaultdict(Counter)
call_events = defaultdict(Group)
open_shoves = defaultdict(Group)
call_hands = defaultdict(Group)
table_scores = []
placements = Counter()


def position(hero, button, small_blind, big_blind, active, seats):
    if hero == button and hero == small_blind:
        return "SB/button"
    if hero == button:
        return "BTN"
    if hero == small_blind:
        return "SB"
    if hero == big_blind:
        return "BB"
    others = active - {button, small_blind, big_blind}
    ordered = sorted(others, key=lambda seat: (seat - ((big_blind + 1) % seats)) % seats)
    rank = ordered.index(hero)
    early_count = max(1, len(ordered) // 2)
    if rank < early_count:
        return "early"
    if rank == len(ordered) - 1:
        return "late"
    return "middle"


def add(key, points, chips, showdown, win):
    groups[key].add(points, chips, showdown, win)


with gzip.open(INPUT, "rt", encoding="utf-8") as stream:
    header = json.loads(next(stream))
    own_id = header["you"]
    table_number = 0
    for table_line in stream:
        table = json.loads(table_line)
        private_line = next(stream, None)
        if private_line is None:
            break
        private = json.loads(private_line)["you"]
        if own_id not in table["seats"]:
            continue
        table_number += 1
        hero = table["seats"].index(own_id)
        cards_by_hand = private["cards"]
        last_points = 0.0
        own_placement = None
        for hand in table["hands"]:
            hand_index = hand["hand"] - 1
            cards = cards_by_hand[hand_index] if hand_index < len(cards_by_hand) else []
            before = hand["stacks_before"]
            after = hand["stacks_after"]
            active = {seat for seat, stack in enumerate(before) if stack > 0}
            if hero in active and after[hero] == 0 and own_placement is None:
                own_placement = len(active)
            last_points = float(hand["equity_after"][hero])
            if not cards:
                continue
            counts["dealt"] += 1
            points = float(hand["equity_after"][hero] - hand["equity_before"][hero])
            chips = float(after[hero] - before[hero])
            field = len(active)
            stack_bb = before[hero] / max(1, hand["blinds"][1])
            blind_events = [e for e in hand["events"] if e["kind"] == "blind"]
            blind_events.sort(key=lambda e: e.get("amount", 0))
            small_blind = blind_events[0]["seat"] if blind_events else -1
            big_blind = blind_events[-1]["seat"] if len(blind_events) > 1 else -1
            pos = position(hero, hand["button"], small_blind, big_blind, active, len(table["seats"]))

            pre_actions = []
            post_actions = []
            my_calls = []
            my_bets = []
            live = set(active)
            board_count = 0
            street = "preflop"
            street_bets = defaultdict(float)
            pot = 0.0
            last_wager = None
            hero_bet_on_street = False
            prior_voluntary = False
            first_action_seen = False
            first_in_hand = False

            for event in hand["events"]:
                kind = event["kind"]
                actor = event.get("seat")
                amount = float(event.get("amount") or 0)
                if kind == "board":
                    board_count += 1
                    if board_count in (2, 4, 6):
                        street = {2: "flop", 4: "turn", 6: "river"}[board_count]
                        street_bets = defaultdict(float)
                        last_wager = None
                        hero_bet_on_street = False
                    continue
                if kind == "ante":
                    pot += amount
                    continue
                if kind == "blind":
                    pot += amount
                    street_bets[actor] += amount
                    continue
                if kind == "fold":
                    if actor == hero:
                        (pre_actions if street == "preflop" else post_actions).append((kind, street, amount))
                        if street == "preflop" and not first_action_seen:
                            first_action_seen = True
                            first_in_hand = not prior_voluntary
                    live.discard(actor)
                    continue
                if kind == "check":
                    if actor == hero:
                        (pre_actions if street == "preflop" else post_actions).append((kind, street, amount))
                        if street == "preflop" and not first_action_seen:
                            first_action_seen = True
                            first_in_hand = not prior_voluntary
                    continue
                if kind == "raise":
                    previous_max = max(street_bets.values(), default=0.0)
                    prior_bet = street_bets[actor]
                    increment = max(0.0, amount - previous_max)
                    fraction = increment / max(1.0, pot)
                    last_wager = (actor, fraction, hero_bet_on_street and actor != hero)
                    pot += max(0.0, amount - prior_bet)
                    street_bets[actor] = amount
                    if actor == hero:
                        (pre_actions if street == "preflop" else post_actions).append((kind, street, amount))
                        if street == "preflop" and not first_action_seen:
                            first_action_seen = True
                            first_in_hand = not prior_voluntary
                        if street != "preflop":
                            hero_bet_on_street = True
                            my_bets.append((street, fraction))
                    if street == "preflop":
                        prior_voluntary = True
                    continue
                if kind == "call":
                    if actor == hero:
                        (pre_actions if street == "preflop" else post_actions).append((kind, street, amount))
                        if street == "preflop" and not first_action_seen:
                            first_action_seen = True
                            first_in_hand = not prior_voluntary
                        if street != "preflop":
                            fraction = last_wager[1] if last_wager else None
                            raised_our_bet = last_wager[2] if last_wager else False
                            my_calls.append((street, len(live), fraction, raised_our_bet, amount))
                    pot += amount
                    street_bets[actor] += amount
                    if street == "preflop":
                        prior_voluntary = True

            pre_vpip = any(k == "raise" or (k == "call" and amount > 0) for k, _, amount in pre_actions)
            pre_pfr = any(k == "raise" for k, _, _ in pre_actions)
            pre_call = any(k == "call" and amount > 0 for k, _, amount in pre_actions)
            pre_fold = any(k == "fold" for k, _, _ in pre_actions)
            post_call = bool(my_calls)
            post_bet = bool(my_bets)
            post_fold = any(k == "fold" for k, _, _ in post_actions)
            showdown = any(e["kind"] == "show" and e.get("seat") == hero for e in hand["events"])
            win = any(e["kind"] == "win" and e.get("seat") == hero for e in hand["events"])

            add("all", points, chips, showdown, win)
            add(f"field:{field}", points, chips, showdown, win)
            add(f"position:{pos}", points, chips, showdown, win)
            if pre_vpip:
                counts["vpip"] += 1
            if pre_pfr:
                counts["pfr"] += 1
            if first_in_hand:
                bucket = f"{field}:{pos}"
                first_in[bucket]["opportunities"] += 1
                first_in[bucket]["opens"] += bool(pre_actions and pre_actions[0][0] == "raise")
                first_in[f"{field}:all"]["opportunities"] += 1
                first_in[f"{field}:all"]["opens"] += bool(pre_actions and pre_actions[0][0] == "raise")
            if pre_fold:
                add("preflop_fold", points, chips, showdown, win)
            if pre_vpip and not post_call:
                add("vpip_no_post_call", points, chips, showdown, win)
            if pre_call and not post_call:
                add("pre_call_no_post_call", points, chips, showdown, win)
            if pre_pfr and not post_call:
                add("pre_raise_no_post_call", points, chips, showdown, win)
            if post_call:
                add("post_call", points, chips, showdown, win)
                if post_bet:
                    add("post_bet_and_call", points, chips, showdown, win)
                if post_fold:
                    add("post_call_then_fold", points, chips, showdown, win)
                if showdown:
                    add("post_call_showdown", points, chips, showdown, win)
                first_street = my_calls[0][0]
                call_hands[f"first_call:{first_street}"].add(points, chips, showdown, win)
                last_street = my_calls[-1][0]
                call_hands[f"last_call:{last_street}"].add(points, chips, showdown, win)
                if any(live_count > 2 for _, live_count, _, _, _ in my_calls):
                    call_hands["any_multiway"].add(points, chips, showdown, win)
                else:
                    call_hands["heads_up_only"].add(points, chips, showdown, win)
                if any(fraction is not None and fraction >= 0.55 for _, _, fraction, _, _ in my_calls):
                    call_hands["any_big_bet_55pct"].add(points, chips, showdown, win)
                if any(raised_our_bet for _, _, _, raised_our_bet, _ in my_calls):
                    call_hands["called_raise_of_own_bet"].add(points, chips, showdown, win)
            elif post_bet:
                add("post_bet_no_call", points, chips, showdown, win)
            else:
                add("no_post_bet_or_call", points, chips, showdown, win)
            for call in my_calls:
                call_street, live_count, fraction, raised_own, amount = call
                category = "multiway" if live_count > 2 else "heads_up"
                call_events[f"street:{call_street}"].add(points, chips, showdown, win)
                call_events[f"players:{category}"].add(points, chips, showdown, win)
                call_events[f"wager:{'large' if fraction is not None and fraction >= 0.55 else 'small_or_unknown'}"].add(points, chips, showdown, win)
                if raised_own:
                    call_events["raised_own"].add(points, chips, showdown, win)

            if pre_actions and pre_actions[0][0] == "raise" and first_in_hand:
                raise_total = pre_actions[0][2]
                if raise_total >= before[hero] - 1:
                    label = ">10bb" if stack_bb > 10 else "<=10bb"
                    open_shoves[label].add(points, chips, showdown, win)

        table_scores.append(last_points)
        if own_placement is None:
            own_placement = 1 if table["hands"] and table["hands"][-1]["stacks_after"][hero] > 0 else 0
        placements[own_placement] += 1


def show_group(label, name, group, tables):
    print(f"{label:36s} hands={group.n:6d} points/table={group.points/tables:+8.3f} points/hand={group.points/max(1,group.n):+8.4f} bb/hand={group.chips/max(1,group.n):+8.2f} showdown={group.showdowns:6d} wins={group.wins:6d}")


print(f"tables={table_number} dealt={counts['dealt']} VPIP={100*counts['vpip']/counts['dealt']:.2f}% PFR={100*counts['pfr']/counts['dealt']:.2f}%")
print(f"final_points_mean={sum(table_scores)/max(1,len(table_scores)):.3f} placements={dict(sorted(placements.items()))}")
for label in ("all", "preflop_fold", "vpip_no_post_call", "pre_call_no_post_call", "pre_raise_no_post_call", "post_call", "post_call_showdown", "post_call_then_fold", "post_bet_and_call", "post_bet_no_call", "no_post_bet_or_call"):
    show_group(label, label, groups[label], table_number)
print("field stage:")
for field in range(8, 1, -1):
    show_group(f"field:{field}", "", groups[f"field:{field}"], table_number)
print("position:")
for pos in ("early", "middle", "late", "BTN", "SB", "BB", "SB/button"):
    show_group(f"position:{pos}", "", groups[f"position:{pos}"], table_number)
print("first-in opens:")
for field in range(8, 1, -1):
    c = first_in[f"{field}:all"]
    print(f"{field} players: {c['opens']}/{c['opportunities']} = {100*c['opens']/max(1,c['opportunities']):.1f}%")
for key in sorted(k for k in first_in if k.split(':')[0] in ('6','7','8') and not k.endswith(':all')):
    c = first_in[key]
    if c["opportunities"] >= 100:
        print(f"{key:16s} {c['opens']}/{c['opportunities']} = {100*c['opens']/c['opportunities']:.1f}%")
print("postflop call hands:")
for key in sorted(call_hands):
    show_group(key, "", call_hands[key], table_number)
print("postflop call events (hands with repeated calls appear multiple times):")
for key in sorted(call_events):
    show_group(key, "", call_events[key], table_number)
print("first-in open shoves:")
for key in (">10bb", "<=10bb"):
    show_group(key, "", open_shoves[key], table_number)
