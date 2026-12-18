"""Your bot. Start here, run it locally (see README.md), then improve the strategy in `act`.

Your Agent is stateless: the platform may answer any table's turn with any copy of your bot,
so nothing on `self` or in globals is remembered between calls. To remember things at a
table, return `memory` (bytes) with your action; you get it back on your next turn at that
table. It starts empty (b"") at every table and is cut beyond `state.config.memory_bytes`.
"""

import json
import hashlib
import os
import random
from itertools import combinations

import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState


# All Phase 1 policy controls are deliberately visible in this one block.
CONFIG = {
    "preflop": {
        "open_equity": 0.56,
        "call_equity": 0.59,
        "three_bet_equity": 0.66,
        "three_bet_call_equity": 0.63,
        "open_size_bb": 2.5,
        "three_bet_size_ip": 3.0,
        "three_bet_size_oop": 4.0,
    },
    "postflop": {
        "realization": {"heads_up": 0.92, "multiway": 0.82},
        "equity_penalty": {"heads_up": 0.025, "multiway": 0.070},
        "call_margin": 0.020,
        "value_threshold": {"heads_up": 0.69, "multiway": 0.78},
        "value_bet_fractions": (0.25, 1 / 3, 0.50),
        "bluff_threshold": 0.40,
        "bluff_bet_fractions": (0.25, 1 / 3),
        "allow_multiway_bluffs": False,
        "equity_samples": {
            "flop": 12,
            "turn": 14,
            "discard": 14,
            "river": 16,
            "evaluation_budget": 160,
            "minimum": 6,
        },
    },
    "shove_fold": {
        "enabled": True,
        "bubble_plus_one_players": 5,
        "open_max_bb": 10.0,
        "bubble_open_max_bb": 8.0,
        "facing_raise_max_bb": 8.0,
        "bubble_facing_raise_max_bb": 6.0,
        "open_equity_floor": 0.50,
        "bubble_open_equity_floor": 0.56,
        "call_equity_discount": 0.10,
        "bubble_call_equity_discount": 0.16,
        "open_fold_probability": 0.48,
        "bubble_open_fold_probability": 0.56,
        "ev_margin": 0.00,
        "bubble_ev_margin": 0.05,
    },
    "safety": {"memory_limit": 12_000},
}

RANKS = "23456789TJQKA"
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preflop_table.json")


def _load_preflop_table() -> dict[str, dict[str, float]]:
    try:
        with open(DATA_FILE, encoding="utf-8") as source:
            data = json.load(source)
        return data.get("equity", {}) if data.get("variant") == "pittsburgh-v1" else {}
    except (OSError, TypeError, ValueError):
        return {}


PREFLOP_TABLE = _load_preflop_table()


def card_rank(card: str) -> int:
    return RANKS.index(card[0]) + 2


def hand_class(cards: tuple[str, ...]) -> str:
    ordered = sorted(cards, key=lambda card: (-card_rank(card), card[1]))
    suits: dict[str, str] = {}
    pattern = [suits.setdefault(card[1], str(len(suits))) for card in ordered]
    return "".join(card[0] for card in ordered) + "|" + "".join(pattern)


def fallback_preflop_equity(cards: tuple[str, ...], opponents: int) -> float:
    ranks = sorted((card_rank(card) for card in cards), reverse=True)
    paired = len({card[0] for card in cards}) < 3
    suited = len({card[1] for card in cards}) < 3
    connected = max(ranks) - min(ranks) <= 4
    raw = sum(ranks) / 42.0 + (0.16 if paired else 0.0)
    raw += (0.06 if suited else 0.0) + (0.04 if connected else 0.0)
    return max(0.05, min(0.95, raw - 0.045 * max(0, opponents - 1)))


def preflop_equity(cards: tuple[str, ...], opponents: int) -> float:
    entry = PREFLOP_TABLE.get(hand_class(cards))
    if entry:
        exact = entry.get(str(max(1, opponents)))
        if isinstance(exact, (int, float)):
            return float(exact)
        nearest = [(abs(int(key) - opponents), value) for key, value in entry.items()]
        if nearest:
            return float(min(nearest, key=lambda item: item[0])[1])
    return fallback_preflop_equity(cards, opponents)


def _score(cards: tuple[str, ...]) -> int:
    return eval7.evaluate([eval7.Card(card) for card in cards])


def boards_from_state(state: GameState) -> tuple[tuple[str, ...], ...]:
    boards = state.variant.get("boards")
    if isinstance(boards, list) and len(boards) == 2:
        return tuple(tuple(board) for board in boards)
    return (tuple(state.board),)


def best_keep(cards: tuple[str, ...], boards: tuple[tuple[str, ...], ...]) -> tuple[int, int]:
    """Choose the retained pair by combined current turn-board strength."""
    best_pair, best_value = (0, 1), -1
    for pair in combinations(range(len(cards)), 2):
        hole = tuple(cards[index] for index in pair)
        scores = [_score(hole + board) for board in boards if len(board) >= 3]
        value = sum(scores) // len(scores) if scores else 0
        if value > best_value:
            best_pair, best_value = pair, value
    return best_pair


def _opponent_keep(cards: tuple[str, ...], boards: tuple[tuple[str, ...], ...]) -> tuple[int, int]:
    """Approximate an opponent's turn discard from ranks, board matches, and suit potential."""
    best_pair, best_value = (0, 1), -1
    for pair in combinations(range(len(cards)), 2):
        first, second = (cards[index] for index in pair)
        rank_a, rank_b = card_rank(first), card_rank(second)
        value = rank_a + rank_b
        if rank_a == rank_b:
            value += 18
        gap = abs(rank_a - rank_b)
        if gap <= 3:
            value += 4 - gap
        if first[1] == second[1]:
            value += 4
        for board in boards:
            board_ranks = {card_rank(card) for card in board}
            value += 8 * int(rank_a in board_ranks) + 8 * int(rank_b in board_ranks)
            if first[1] == second[1]:
                value += 3 * sum(card[1] == first[1] for card in board)
            for board_rank in board_ranks:
                value += max(0, 3 - abs(rank_a - board_rank))
                value += max(0, 3 - abs(rank_b - board_rank))
        if value > best_value:
            best_pair, best_value = pair, value
    return best_pair


def _sample_count(stage: str, opponents: int) -> int:
    settings = CONFIG["postflop"]["equity_samples"]
    requested = settings[stage]
    # Keep the number of eval7 calls approximately bounded as tables get wider.
    per_sample = 8 * max(1, opponents) + (12 if stage == "discard" else 8)
    budgeted = settings["evaluation_budget"] // per_sample
    return max(settings["minimum"], min(requested, budgeted))


def monte_carlo_equities(
    cards: tuple[str, ...],
    boards: tuple[tuple[str, ...], ...],
    opponents: int,
    *,
    compare_discards: bool = False,
) -> tuple[float, ...]:
    """Estimate two-board showdown share by sampling hidden holes and future runouts.

    On the flop, each sample deals both turns, models the turn discard, then deals both
    rivers. On the turn, the sample models the discard and both rivers. On the river, it
    samples opponents' retained two-card hands. Opponent cards are uniformly sampled; this
    is an equity estimate against random holdings, not a learned range model.

    ``compare_discards`` returns one equity estimate for each retained pair, using common
    sampled deals so the three candidate discards are directly comparable.
    """
    if len(boards) != 2 or len(cards) not in (2, 3) or any(len(board) < 3 for board in boards):
        value = fallback_preflop_equity(cards, opponents)
        return (value, value, value) if compare_discards else (value,)

    stage = (
        "flop" if max(map(len, boards)) == 3
        else "turn" if max(map(len, boards)) == 4 and not compare_discards
        else "discard" if max(map(len, boards)) == 4
        else "river"
    )
    sample_count = _sample_count(stage, opponents)
    pairs = tuple(combinations(range(len(cards)), 2)) if compare_discards else (None,)
    totals = [0.0] * len(pairs)

    seed_material = "|".join((*cards, *(card for board in boards for card in board), str(opponents), stage))
    seed = int.from_bytes(hashlib.blake2b(seed_material.encode(), digest_size=8).digest(), "big")
    rng = random.Random(seed)
    known = set(cards)
    for board in boards:
        known.update(board)
    unseen = [rank + suit for rank in RANKS for suit in "cdhs" if rank + suit not in known]

    for _ in range(sample_count):
        simulated_boards = [list(board) for board in boards]
        hole_size = 3 if max(map(len, boards)) < 5 else 2
        missing_turns = sum(max(0, 4 - len(board)) for board in simulated_boards)
        missing_rivers = sum(max(0, 5 - max(4, len(board))) for board in simulated_boards)
        draw_count = opponents * hole_size + missing_turns + missing_rivers
        if draw_count > len(unseen):
            break
        draw = rng.sample(unseen, draw_count)
        cursor = 0
        opponent_holes = []
        for _opponent in range(opponents):
            opponent_holes.append(tuple(draw[cursor : cursor + hole_size]))
            cursor += hole_size
        for board in simulated_boards:
            while len(board) < 4:
                board.append(draw[cursor])
                cursor += 1

        opponent_kept = []
        for opponent_cards in opponent_holes:
            if len(opponent_cards) == 3:
                keep = _opponent_keep(opponent_cards, tuple(tuple(board) for board in simulated_boards))
                opponent_kept.append(tuple(opponent_cards[index] for index in keep))
            else:
                opponent_kept.append(opponent_cards)

        hero_kept_options = []
        if compare_discards:
            hero_kept_options = [tuple(cards[index] for index in pair) for pair in pairs]
        elif len(cards) == 2:
            hero_kept_options = [cards]
        else:
            keep = best_keep(cards, tuple(tuple(board) for board in simulated_boards))
            hero_kept_options = [tuple(cards[index] for index in keep)]

        for board in simulated_boards:
            while len(board) < 5:
                board.append(draw[cursor])
                cursor += 1
        final_boards = tuple(tuple(board) for board in simulated_boards)

        opponent_scores = [
            tuple(_score(hole + board) for board in final_boards) for hole in opponent_kept
        ]
        for option_index, hero_hole in enumerate(hero_kept_options):
            share = 0.0
            for board_index, board in enumerate(final_boards):
                hero_score = _score(hero_hole + board)
                scores = [hands[board_index] for hands in opponent_scores]
                best_score = max((hero_score, *scores))
                if hero_score == best_score:
                    share += 0.5 / (1 + sum(score == best_score for score in scores))
            totals[option_index] += share

    denominator = max(1, sample_count)
    return tuple(value / denominator for value in totals)


def postflop_equity(
    cards: tuple[str, ...], boards: tuple[tuple[str, ...], ...], opponents: int
) -> float:
    """Future-runout equity used by postflop betting; discard choice has its own shared-sample call."""
    return monte_carlo_equities(cards, boards, opponents)[0]


def active_opponents(state: GameState) -> int:
    return sum(
        seat.status in ("active", "all_in") and seat.seat != state.seat for seat in state.seats
    )


def passive(state: GameState) -> Action:
    if state.can("check"):
        return Action.check()
    if state.can("fold"):
        return Action.fold()
    legal = state.legal_actions[0]
    return Action(legal.kind, legal.min_amount)


def clamped_raise(state: GameState, target: float) -> Action | None:
    legal = state.can("raise")
    if legal is None:
        return None
    return Action.raise_to(max(legal.min_amount, min(legal.max_amount, round(target))))

# Load anything heavy (models, lookup tables) here, at import time: it happens once and every
# call shares it. If you use a model, also run one throwaway prediction here: libraries such
# as PyTorch finish setting up on first use, and a slow decision counts as a miss.


def is_preflop(state: GameState) -> bool:
    return not any(boards_from_state(state))


def retained_cards(state: GameState) -> tuple[str, ...]:
    discarded = state.variant.get("discarded", ())
    if isinstance(discarded, str):
        discarded = (discarded,)
    removed = set(discarded) if isinstance(discarded, (list, tuple, set)) else set()
    kept = tuple(card for card in state.cards if card not in removed)
    return kept if len(kept) == 2 else state.cards


def preflop_action(state: GameState) -> Action:
    equity = preflop_equity(state.cards, active_opponents(state))
    raises = sum(event.kind == "raise" for event in state.history)
    bb = state.blinds.big_blind
    if state.to_call == 0:
        if equity >= CONFIG["preflop"]["open_equity"]:
            return clamped_raise(state, CONFIG["preflop"]["open_size_bb"] * bb) or passive(state)
        return passive(state)
    if raises and equity >= CONFIG["preflop"]["three_bet_equity"]:
        key = "three_bet_size_ip" if state.seat != state.button else "three_bet_size_oop"
        target = CONFIG["preflop"][key] * max(bb, state.to_call)
        return clamped_raise(state, target) or Action.call()
    threshold = (
        CONFIG["preflop"]["three_bet_call_equity"]
        if raises >= 2
        else CONFIG["preflop"]["call_equity"]
    )
    return Action.call() if equity >= threshold and state.can("call") else passive(state)


def postflop_action(state: GameState) -> Action:
    multiway = active_opponents(state) > 1
    mode = "multiway" if multiway else "heads_up"
    equity = postflop_equity(
        retained_cards(state), boards_from_state(state), active_opponents(state)
    )
    if state.to_call:
        required = state.to_call / max(1, state.pot + state.to_call)
        adjusted = (
            equity * CONFIG["postflop"]["realization"][mode]
            - CONFIG["postflop"]["equity_penalty"][mode]
        )
        if adjusted >= required + CONFIG["postflop"]["call_margin"] and state.can("call"):
            return Action.call()
        return passive(state)
    if equity >= CONFIG["postflop"]["value_threshold"][mode]:
        return clamped_raise(
            state, state.pot * CONFIG["postflop"]["value_bet_fractions"][0]
        ) or passive(state)
    may_bluff = not multiway or CONFIG["postflop"]["allow_multiway_bluffs"]
    if may_bluff and equity <= CONFIG["postflop"]["bluff_threshold"]:
        return clamped_raise(
            state, state.pot * CONFIG["postflop"]["bluff_bet_fractions"][0]
        ) or passive(state)
    return passive(state)


def _hero_seat_index(state: GameState) -> int:
    return next(index for index, seat in enumerate(state.seats) if seat.seat == state.seat)


def _aggressor_index(state: GameState, hero_index: int) -> int | None:
    by_seat = {seat.seat: index for index, seat in enumerate(state.seats)}
    for event in reversed(state.history):
        if event.kind == "raise" and event.seat in by_seat:
            index = by_seat[event.seat]
            if index != hero_index:
                return index
    candidates = [
        (index, seat.bet)
        for index, seat in enumerate(state.seats)
        if index != hero_index and seat.status in ("active", "all_in")
    ]
    return max(candidates, key=lambda item: item[1])[0] if candidates else None


def _stacks_after_fold(state: GameState, hero_index: int, aggressor_index: int | None) -> list[float]:
    stacks = [float(seat.stack) for seat in state.seats]
    if aggressor_index is not None:
        stacks[aggressor_index] += state.pot
    else:
        live = [
            index
            for index, seat in enumerate(state.seats)
            if index != hero_index and seat.status in ("active", "all_in") and seat.stack > 0
        ]
        if live:
            stacks[live[0]] += state.pot
    return stacks


def _stacks_if_check(state: GameState) -> list[float]:
    """Neutral status-quo estimate: distribute the current pot evenly among live hands."""
    stacks = [float(seat.stack) for seat in state.seats]
    live = [
        index
        for index, seat in enumerate(state.seats)
        if seat.status in ("active", "all_in")
    ]
    if live:
        share = state.pot / len(live)
        for index in live:
            stacks[index] += share
    return stacks


def shove_fold_action(state: GameState) -> Action | None:
    """Short-stack preflop policy: compare fold, call, and shove by ICM prize equity."""
    settings = CONFIG["shove_fold"]
    if not settings["enabled"] or state.phase != "betting" or not is_preflop(state):
        return None

    hero_index = _hero_seat_index(state)
    hero = state.seats[hero_index]
    big_blind = max(1, state.blinds.big_blind)
    if hero.stack <= 0:
        return None

    bubble = state.players_remaining <= settings["bubble_plus_one_players"]
    max_bb = settings[
        "bubble_facing_raise_max_bb" if bubble else "facing_raise_max_bb"
    ] if state.to_call else settings[
        "bubble_open_max_bb" if bubble else "open_max_bb"
    ]
    if hero.stack / big_blind > max_bb:
        return None

    # A jam is normally evaluated against one caller; the table equity averages across
    # callers and would be too low to serve as a heads-up showdown probability here.
    equity = preflop_equity(state.cards, 1)
    discount = settings[
        "bubble_call_equity_discount" if bubble else "call_equity_discount"
    ]
    called_equity = max(0.0, min(1.0, equity - discount))
    aggressor = _aggressor_index(state, hero_index)
    payouts = state.config.payouts
    if not payouts:
        return passive(state)

    cache: dict[tuple[float, ...], float] = {}

    def hero_icm(stacks: list[float]) -> float:
        key = tuple(stacks)
        if key not in cache:
            cache[key] = poker_agent_sdk.icm(key, payouts)[hero_index]
        return cache[key]

    fold_ev = hero_icm(_stacks_after_fold(state, hero_index, aggressor))
    margin = fold_ev * settings["bubble_ev_margin" if bubble else "ev_margin"]
    call_legal = state.can("call")
    raise_legal = state.can("raise")

    if state.to_call == 0:
        if raise_legal is None:
            return passive(state)
        equity_floor = settings["bubble_open_equity_floor" if bubble else "open_equity_floor"]
        if equity < equity_floor:
            return passive(state)
        eligible_callers = [
            seat
            for seat in state.seats
            if seat.seat != state.seat and seat.status == "active" and seat.stack > 0
        ]
        base_fold = settings[
            "bubble_open_fold_probability" if bubble else "open_fold_probability"
        ]
        fold_probability = max(0.10, base_fold - 0.05 * max(0, len(eligible_callers) - 1))
        caller_index = max(
            (index for index, seat in enumerate(state.seats) if index != hero_index and seat.status == "active"),
            key=lambda index: state.seats[index].stack,
            default=None,
        )
        if caller_index is None:
            return passive(state)
        caller = state.seats[caller_index]
        shove_total = hero.stack + hero.bet
        caller_extra = min(caller.stack, max(0, shove_total - caller.bet))
        if caller_extra <= 0:
            return passive(state)

        uncontested = [float(seat.stack) for seat in state.seats]
        uncontested[hero_index] += state.pot
        called_win = [float(seat.stack) for seat in state.seats]
        called_win[hero_index] += state.pot + caller_extra
        called_win[caller_index] -= caller_extra
        called_loss = [float(seat.stack) for seat in state.seats]
        called_loss[hero_index] = 0.0
        called_loss[caller_index] += state.pot + hero.stack
        shove_ev = (
            fold_probability * hero_icm(uncontested)
            + (1.0 - fold_probability)
            * (
                called_equity * hero_icm(called_win)
                + (1.0 - called_equity) * hero_icm(called_loss)
            )
        )
        baseline_ev = hero_icm(_stacks_if_check(state))
        if shove_ev > baseline_ev + margin:
            return Action.raise_to(raise_legal.max_amount)
        return passive(state)

    call_ev = float("-inf")
    if call_legal is not None:
        call_amount = min(hero.stack, state.to_call)
        called_win = [float(seat.stack) for seat in state.seats]
        called_win[hero_index] += state.pot
        called_loss = [float(seat.stack) for seat in state.seats]
        called_loss[hero_index] = hero.stack - call_amount
        if aggressor is not None:
            called_loss[aggressor] += state.pot + call_amount
        call_ev = (
            called_equity * hero_icm(called_win)
            + (1.0 - called_equity) * hero_icm(called_loss)
        )

    shove_ev = float("-inf")
    if raise_legal is not None:
        callers = [
            index
            for index, seat in enumerate(state.seats)
            if index != hero_index and seat.status == "active" and seat.stack > 0
        ]
        caller_index = aggressor if aggressor in callers else max(
            callers, key=lambda index: state.seats[index].stack, default=None
        )
        if caller_index is not None:
            caller = state.seats[caller_index]
            shove_total = hero.stack + hero.bet
            caller_extra = min(caller.stack, max(0, shove_total - caller.bet))
            fold_probability = max(0.05, 0.25 - 0.05 * max(0, len(callers) - 1))
            called_win = [float(seat.stack) for seat in state.seats]
            called_win[hero_index] += state.pot + caller_extra
            called_win[caller_index] -= caller_extra
            called_loss = [float(seat.stack) for seat in state.seats]
            called_loss[hero_index] = 0.0
            called_loss[caller_index] += state.pot + hero.stack
            uncontested = [float(seat.stack) for seat in state.seats]
            uncontested[hero_index] += state.pot
            shove_ev = (
                fold_probability * hero_icm(uncontested)
                + (1.0 - fold_probability)
                * (
                    called_equity * hero_icm(called_win)
                    + (1.0 - called_equity) * hero_icm(called_loss)
                )
            )

    if shove_ev > max(fold_ev + margin, call_ev):
        return Action.raise_to(raise_legal.max_amount)
    if call_legal is not None and call_ev > fold_ev + margin:
        return Action.call()
    return passive(state)


def decide(state: GameState) -> Action:
    if state.phase == "discard":
        boards = boards_from_state(state)
        pairs = tuple(combinations(range(len(state.cards)), 2))
        equities = monte_carlo_equities(
            state.cards, boards, active_opponents(state), compare_discards=True
        )
        kept = pairs[max(range(len(pairs)), key=equities.__getitem__)]
        discarded = next(index for index in range(len(state.cards)) if index not in kept)
        return Action("discard", cards=(discarded,))
    if state.phase != "betting":
        return passive(state)
    if is_preflop(state):
        shove_action = shove_fold_action(state)
        if shove_action is not None:
            return shove_action
    return preflop_action(state) if is_preflop(state) else postflop_action(state)


class Agent(poker_agent_sdk.Agent):
    def act(self, state: GameState, memory: bytes) -> tuple[Action, bytes]:
        # Phase 2 will use this memory for opponent statistics. It is defensive now, so a
        # truncated value never turns a decision into an exception or automatic action.
        try:
            saved = json.loads(memory) if memory else {}
            memory_out = json.dumps(saved, separators=(",", ":")).encode()
        except (TypeError, ValueError, UnicodeDecodeError):
            memory_out = b"{}"
        if len(memory_out) > CONFIG["safety"]["memory_limit"]:
            memory_out = b"{}"
        try:
            return decide(state), memory_out
        except (IndexError, KeyError, TypeError, ValueError):
            return passive(state), memory_out
