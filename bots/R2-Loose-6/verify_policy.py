"""Small local policy check that does not require the tournament SDK installation."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


class Action:
    def __init__(self, kind, amount=None):
        self.kind = kind
        self.amount = amount

    @classmethod
    def check(cls):
        return cls("check")

    @classmethod
    def fold(cls):
        return cls("fold")

    @classmethod
    def call(cls):
        return cls("call")

    @classmethod
    def raise_to(cls, amount):
        return cls("raise", amount)


eval7 = types.ModuleType("eval7")
eval7.Card = lambda card: card
eval7.evaluate = lambda cards: 0
sdk = types.ModuleType("poker_agent_sdk")
sdk.Action = Action
sdk.GameState = object
sdk.Agent = type("Agent", (), {})
sdk.icm = lambda stacks, payouts: [0.0] * len(stacks)
sys.modules["eval7"] = eval7
sys.modules["poker_agent_sdk"] = sdk

spec = importlib.util.spec_from_file_location("agent", Path(__file__).with_name("agent.py"))
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


class State(SimpleNamespace):
    def can(self, kind):
        return next((action for action in self.legal_actions if action.kind == kind), None)


def state_for(cards, seat, to_call, bet):
    seats = [SimpleNamespace(seat=i, stack=2000, bet=0, status="active") for i in range(8)]
    seats[seat].stack = 2000
    seats[seat].bet = bet
    seats[0].bet = 10
    seats[1].bet = 20
    legal = (
        [
            SimpleNamespace(kind="fold", min_amount=0, max_amount=0),
            SimpleNamespace(kind="call", min_amount=to_call, max_amount=to_call),
            SimpleNamespace(kind="raise", min_amount=40, max_amount=2000),
        ]
        if to_call
        else [
            SimpleNamespace(kind="check", min_amount=0, max_amount=0),
            SimpleNamespace(kind="raise", min_amount=40, max_amount=2000),
        ]
    )
    return State(
        cards=cards,
        phase="betting",
        variant={"boards": [[], []], "discarded": []},
        history=(SimpleNamespace(kind="blind"), SimpleNamespace(kind="blind")),
        seats=seats,
        seat=seat,
        button=5,
        blinds=SimpleNamespace(big_blind=20),
        to_call=to_call,
        legal_actions=legal,
        pot=30,
        players_remaining=8,
    )


cards = ("As", "Ad", "3h")
assert agent.hand_class(cards) == "AA3|012"
assert abs(agent.preflop_equity(cards, 7) - 0.236875) < 1e-12
weights = agent.PREFLOP_CLASS_WEIGHTS
total_weight = sum(weights.values())
reference_frequency = sum(
    weight
    for key, weight in weights.items()
    if agent.PREFLOP_COLUMNS[1][key] >= agent.CONFIG["preflop"]["open_equity"]["6_plus"]
) / total_weight
for opponents in range(1, 8):
    cutoff = agent.open_equity_threshold(
        state_for(cards, seat=1, to_call=0, bet=20), opponents
    )
    frequency = sum(
        weight
        for key, weight in weights.items()
        if agent.PREFLOP_COLUMNS[opponents][key] >= cutoff
    ) / total_weight
    assert abs(frequency - reference_frequency) <= 0.02, (opponents, frequency)
print(f"Mapped 6+ opening range: {reference_frequency:.1%} of deals across opponent counts 1-7.")
assert agent.preflop_equity(cards, 7) >= agent.open_equity_threshold(
    state_for(cards, seat=1, to_call=0, bet=20), 7
)

bb = state_for(cards, seat=1, to_call=0, bet=20)
bb_action = agent.decide(bb)
assert bb_action.kind == "raise", (bb_action.kind, agent.preflop_equity(cards, 7))

sb = state_for(cards, seat=0, to_call=10, bet=10)
sb_action = agent.decide(sb)
assert sb_action.kind == "raise", (sb_action.kind, agent.preflop_equity(cards, 7))

weak = ("2c", "3d", "4h")
weak_sb = state_for(weak, seat=0, to_call=10, bet=10)
assert agent.decide(weak_sb).kind == "fold"
weak_bb = state_for(weak, seat=1, to_call=0, bet=20)
assert agent.decide(weak_bb).kind == "check"

assert agent.preflop_unopened(sb)
sb.history += (SimpleNamespace(kind="call"),)
assert not agent.preflop_unopened(sb)

print("AA3 at 8-handed/100BB: BB raises; SB raises over blinds without limping.")
print("Weak first-in hand: SB folds; BB checks its free option.")
