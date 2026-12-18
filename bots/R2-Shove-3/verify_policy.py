"""Exercise the shove/fold branch with crafted preflop states; not submitted."""

from poker_agent_protocol.game import Event, is_legal
from poker_agent_sdk import Action, BlindLevel, GameState, LegalAction, Seat, TableConfig

import agent


def sample_state(cards, *, remaining=5, stack=100, to_call=0):
    seats = [Seat(0, stack, 10, "active")]
    seats.extend(Seat(index, 400, 20 if index == 1 else 0, "active") for index in range(1, 8))
    legal = [LegalAction("fold")]
    if to_call == 0:
        legal = [LegalAction("check"), LegalAction("raise", 40, stack + 10)]
    else:
        legal.extend((LegalAction("call"), LegalAction("raise", 60, stack + 10)))
    return GameState(
        events=(), hand_number=20, seat=0, cards=cards, board=(), pot=30 + to_call,
        to_call=to_call, legal_actions=tuple(legal),
        history=(Event("raise", seat=1, amount=50),) if to_call else (),
        seats=tuple(seats), button=7, blind_level=1, blinds=BlindLevel(10, 20),
        hands_until_next_level=10, players_remaining=remaining, bust_order=(),
        config=TableConfig(
            table_id="crafted", seat=0, players=8, variant="pittsburgh-v1",
            starting_stack=2000, blinds=(BlindLevel(10, 20),), hands_per_level=20,
            hand_cap=250, payouts=(50, 30, 20), decision_ms=1, memory_bytes=65536,
        ),
        variant={"boards": [[], []]},
    )


cases = (
    ("bubble premium hand", sample_state(("As", "Ah", "Ad")), "raise"),
    ("bubble weak hand", sample_state(("2c", "3d", "4h")), "check"),
    ("raised pot premium hand", sample_state(("As", "Ah", "Ad"), to_call=40), None),
)
for label, state, expected in cases:
    action = agent.shove_fold_action(state)
    if action is None:
        action = agent.preflop_action(state)
    assert is_legal(action, state.legal_actions), (label, action)
    if expected is not None:
        assert action.kind == expected, (label, action)
    print(f"{label}: {action.kind} {action.amount}")
