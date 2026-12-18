"""Preflop-only deep-stack self-play frequency check using the local policy stubs."""

import random
from collections import deque
from types import SimpleNamespace

import verify_policy as policy

policy.agent.CONFIG["shove_fold"]["enabled"] = False


def simulate(players, hands, seed=20261112):
    rng = random.Random(seed + players)
    deck = tuple(rank + suit for rank in policy.agent.RANKS for suit in "cdhs")
    vpip = pfr = dealt = 0
    button = 0
    for _ in range(hands):
        cards = rng.sample(deck, players * 3)
        holes = [tuple(cards[i * 3 : (i + 1) * 3]) for i in range(players)]
        bets = [0.0] * players
        stacks = [1000.0] * players
        statuses = ["active"] * players
        small_blind = button if players == 2 else (button + 1) % players
        big_blind = (button + 1) % players if players == 2 else (button + 2) % players
        bets[small_blind] = 5.0
        bets[big_blind] = 10.0
        stacks[small_blind] = 995.0
        stacks[big_blind] = 990.0
        history = [
            SimpleNamespace(kind="blind", seat=small_blind),
            SimpleNamespace(kind="blind", seat=big_blind),
        ]
        hand_vpip = set()
        hand_pfr = set()
        max_bet, last_raise = 10.0, 10.0
        first = (big_blind + 1) % players
        pending = deque((first + offset) % players for offset in range(players))
        while pending and sum(status == "active" for status in statuses) > 1:
            seat = pending.popleft()
            if statuses[seat] != "active":
                continue
            to_call = max_bet - bets[seat]
            min_raise = max_bet + last_raise
            legal = []
            if to_call:
                legal.extend(("fold", "call"))
            else:
                legal.append("check")
            if stacks[seat] + bets[seat] >= min_raise:
                legal.append("raise")
            actions = [
                SimpleNamespace(
                    kind=kind,
                    min_amount=min_raise if kind == "raise" else 0,
                    max_amount=stacks[seat] + bets[seat],
                )
                for kind in legal
            ]
            state = policy.State(
                cards=holes[seat],
                phase="betting",
                variant={"boards": [[], []], "discarded": []},
                history=tuple(history),
                seats=[
                    SimpleNamespace(seat=i, stack=stacks[i], bet=bets[i], status=statuses[i])
                    for i in range(players)
                ],
                seat=seat,
                button=button,
                blinds=SimpleNamespace(big_blind=10),
                to_call=to_call,
                legal_actions=actions,
                pot=sum(bets),
                players_remaining=players,
            )
            action = policy.agent.decide(state)
            if action.kind == "fold":
                statuses[seat] = "folded"
                history.append(SimpleNamespace(kind="fold", seat=seat))
            elif action.kind == "call":
                amount = min(stacks[seat], to_call)
                stacks[seat] -= amount
                bets[seat] += amount
                hand_vpip.add(seat)
                history.append(SimpleNamespace(kind="call", seat=seat))
            elif action.kind == "raise":
                target = float(action.amount)
                last_raise = target - max_bet
                stacks[seat] -= target - bets[seat]
                bets[seat] = max_bet = target
                hand_vpip.add(seat)
                hand_pfr.add(seat)
                history.append(SimpleNamespace(kind="raise", seat=seat))
                pending = deque(
                    (seat + offset) % players
                    for offset in range(1, players)
                    if statuses[(seat + offset) % players] == "active"
                )
            else:
                history.append(SimpleNamespace(kind="check", seat=seat))
        vpip += len(hand_vpip)
        pfr += len(hand_pfr)
        dealt += players
        button = (button + 1) % players
    return 100 * vpip / dealt, 100 * pfr / dealt


if __name__ == "__main__":
    for count in (8, 6, 5, 4, 3, 2):
        vpip, pfr = simulate(count, 5000)
        print(f"{count}-handed: VPIP={vpip:.1f}% PFR={pfr:.1f}%")
