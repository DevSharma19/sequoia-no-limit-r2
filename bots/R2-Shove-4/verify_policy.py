"""Verify equity interpolation, percentile mapping, and requested short-stack settings."""

from types import SimpleNamespace
from itertools import combinations

import agent
from poker_agent_sdk import BlindLevel, GameState, LegalAction, Seat, TableConfig


assert agent.CONFIG["preflop"]["open_equity"] == {
    "6_plus": 0.56,
    "4_5": 0.53,
    "3": 0.50,
}
assert agent.CONFIG["preflop"]["heads_up_small_blind_open_frequency"] == 0.80
assert agent.CONFIG["shove_fold"]["short_handed_open_max_bb"] == 15.0
assert agent.CONFIG["shove_fold"]["call_equity_discount"] == 0.14
assert agent.CONFIG["shove_fold"]["bubble_call_equity_discount"] == 0.18
assert agent.call_equity_discount(SimpleNamespace(players_remaining=2)) == 0.0
assert agent.call_equity_discount(SimpleNamespace(players_remaining=5)) == 0.18
assert agent.call_equity_discount(SimpleNamespace(players_remaining=6)) == 0.14

weights = agent.PREFLOP_CLASS_WEIGHTS
total = sum(weights.values())
assert total == 22_100, total
for target in (0.56, 0.53, 0.50, 0.46, 0.52):
    reference = sum(
        weight
        for key, weight in weights.items()
        if agent.PREFLOP_COLUMNS[1][key] >= target
    ) / total
    mapped = []
    for opponents in range(1, 8):
        cutoff = agent.preflop_equity_cutoff(target, opponents)
        frequency = sum(
            weight
            for key, weight in weights.items()
            if agent.PREFLOP_COLUMNS[opponents][key] >= cutoff
        ) / total
        assert abs(frequency - reference) <= 0.02, (target, opponents, reference, frequency)
        mapped.append(round(cutoff, 4))
    print(f"heads_up_target={target:.2f} deal_frequency={reference:.3f} cutoffs_by_opponents={mapped}")

hu_sb_cutoff = agent.preflop_equity_for_frequency(0.80)
hu_sb_frequency = sum(
    weight
    for key, weight in weights.items()
    if agent.PREFLOP_COLUMNS[1][key] >= hu_sb_cutoff
) / total
assert 0.78 <= hu_sb_frequency <= 0.82, hu_sb_frequency
print(f"heads_up_sb_target_frequency=0.80 cutoff={hu_sb_cutoff:.6f} actual_frequency={hu_sb_frequency:.3f}")

example = ("2c", "2d", "2h")
entry = agent.PREFLOP_TABLE[agent.hand_class(example)]
expected_three = (entry["2"] + entry["4"]) / 2
assert abs(agent.preflop_equity(example, 3) - expected_three) < 1e-12
print(f"lookup_opponents=3 interpolated_equity={agent.preflop_equity(example, 3):.6f}")
for opponents in (1, 2, 3, 4, 5, 6, 7):
    raw = agent.preflop_equity(example, opponents)
    adjusted = agent.discounted_preflop_equity(example, opponents, raw, 0.14)
    assert 0.0 <= adjusted <= raw, (opponents, raw, adjusted)
    print(f"call_discount_opponents={opponents} raw={raw:.6f} adjusted={adjusted:.6f}")
print("heads_up_call_discount=0; bubble=0.18; normal=0.14")


def heads_up_state(cards, stack):
    seats = (
        Seat(0, stack, 10, "active"),
        Seat(1, 400, 20, "active"),
        *(Seat(index, 0, 0, "busted") for index in range(2, 8)),
    )
    return GameState(
        events=(), hand_number=1, seat=0, cards=cards, board=(), pot=30, to_call=0,
        legal_actions=(LegalAction("check"), LegalAction("raise", 40, stack + 10)),
        history=(), seats=seats, button=0, blind_level=1, blinds=BlindLevel(10, 20),
        hands_until_next_level=10, players_remaining=2, bust_order=(),
        config=TableConfig(
            table_id="hu-frequency", seat=0, players=8, variant="pittsburgh-v1",
            starting_stack=2000, blinds=(BlindLevel(10, 20),), hands_per_level=20,
            hand_cap=250, payouts=(50, 30, 20), decision_ms=1, memory_bytes=65536,
        ),
        variant={"boards": [[], []], "discarded": []},
    )


representatives = {}
deck = tuple(rank + suit for rank in agent.RANKS for suit in "cdhs")
for cards in combinations(deck, 3):
    representatives.setdefault(agent.hand_class(cards), cards)
for stack in (320, 300):
    opened = sum(
        weight
        for key, weight in weights.items()
        if agent.decide(heads_up_state(representatives[key], stack)).kind == "raise"
    )
    print(f"heads_up_sb_stack_bb={stack / 20:g} open_frequency={opened / total:.3f}")

premium = heads_up_state(("As", "Ah", "Ad"), 300)
print(
    "premium_hu_15bb:",
    f"equity={agent.preflop_equity(premium.cards, agent.active_opponents(premium)):.4f}",
    f"cutoff={agent.open_equity_threshold(premium):.4f}",
    f"action={agent.decide(premium).kind}",
)
hero_idx = agent._hero_seat_index(premium)
called_win = [float(seat.stack) for seat in premium.seats]
called_win[hero_idx] += premium.pot + 290
called_win[1] -= 290
called_loss = [float(seat.stack) for seat in premium.seats]
called_loss[hero_idx] = 0.0
called_loss[1] += premium.pot + premium.seats[hero_idx].stack
uncontested = [float(seat.stack) for seat in premium.seats]
uncontested[hero_idx] += premium.pot
base = agent._stacks_if_check(premium)
icm = agent.poker_agent_sdk.icm
eq = agent.preflop_equity(premium.cards, 1)
ev = 0.56 * icm(uncontested, premium.config.payouts)[0] + 0.44 * (
    eq * icm(called_win, premium.config.payouts)[0]
    + (1 - eq) * icm(called_loss, premium.config.payouts)[0]
)
print(
    "premium_hu_15bb_ev:",
    f"baseline={icm(base, premium.config.payouts)[0]:.4f}",
    f"shove={ev:.4f}",
    f"uncontested={icm(uncontested, premium.config.payouts)[0]:.4f}",
    f"called_win={icm(called_win, premium.config.payouts)[0]:.4f}",
    f"called_loss={icm(called_loss, premium.config.payouts)[0]:.4f}",
)
