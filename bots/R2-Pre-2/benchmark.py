"""Small latency probe for the equity paths; not included in the submission."""

import statistics
import time

import agent
from poker_agent_sdk import BlindLevel, GameState, LegalAction, Seat, TableConfig


def state_for(board_size: int, opponents: int, phase: str = "betting") -> GameState:
    board_a = ("Js", "Ts", "2c", "7d", "4h")[:board_size]
    board_b = ("Ah", "Kd", "5c", "8d", "3s")[:board_size]
    seats = tuple(
        Seat(index, 1500, 0, "active") for index in range(opponents + 1)
    )
    legal = (
        (LegalAction("discard"),)
        if phase == "discard"
        else (LegalAction("check"), LegalAction("raise", 40, 1500), LegalAction("fold"))
    )
    config = TableConfig(
        table_id="latency",
        seat=0,
        players=opponents + 1,
        variant="pittsburgh-v1",
        starting_stack=2000,
        blinds=(BlindLevel(10, 20),),
        hands_per_level=20,
        hand_cap=250,
        payouts=(50, 30, 20),
        decision_ms=1,
        memory_bytes=65536,
    )
    return GameState(
        events=(),
        hand_number=10,
        seat=0,
        cards=("As", "Kh", "Qd"),
        board=board_a,
        pot=100,
        to_call=0,
        legal_actions=legal,
        history=(),
        seats=seats,
        button=0,
        blind_level=0,
        blinds=BlindLevel(10, 20),
        hands_until_next_level=10,
        players_remaining=8,
        bust_order=(),
        config=config,
        variant={"boards": [board_a, board_b], "discarded": ["Qd"] if board_size == 5 else []},
        phase=phase,
    )


def measure(label: str, state: GameState, repeats: int = 25) -> None:
    bot = agent.Agent()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        bot.act(state, b"")
        samples.append(time.perf_counter_ns() - started)
    samples.sort()
    p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))]
    print(f"{label}: median={statistics.median(samples):.0f}ns p95={p95}ns max={samples[-1]}ns")


for board_size in (3, 4, 5):
    for opponents in (1, 7):
        measure(f"betting board={board_size} opponents={opponents}", state_for(board_size, opponents))
measure("discard opponents=1", state_for(4, 1, "discard"))
measure("discard opponents=7", state_for(4, 7, "discard"))
