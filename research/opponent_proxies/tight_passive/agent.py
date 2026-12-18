"""Your bot. Start here, run it locally (see README.md), then improve the strategy in `act`.

Your Agent is stateless: the platform may answer any table's turn with any copy of your bot,
so nothing on `self` or in globals is remembered between calls. To remember things at a
table, return `memory` (bytes) with your action; you get it back on your next turn at that
table. It starts empty (b"") at every table and is cut beyond `state.config.memory_bytes`.
"""

import json
from bisect import bisect_left
import hashlib
import os
import random
from itertools import combinations

import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState


# All Phase 1 policy controls are deliberately visible in this one block.
CONFIG = {'preflop': {'open_equity': {'6_plus': 0.52, '4_5': 0.56, '3': 0.54},
             'open_equity_6_plus_by_position': {'early': 0.65,
                                                'middle': 0.62,
                                                'late': 0.6,
                                                'button': 0.58,
                                                'small_blind': 0.57,
                                                'big_blind': 0.58},
             'heads_up_small_blind_open_frequency': 0.7,
             'call_equity': 0.58,
             'three_bet_equity': 0.75,
             'three_bet_call_equity': 0.63,
             'open_size_bb': 2.5,
             'three_bet_size_ip': 3.0,
             'three_bet_size_oop': 4.0,
             'limp_floor': 0.55},
 'postflop': {'realization': {'heads_up': 0.9, 'multiway': 0.8},
              'equity_penalty': {'heads_up': 0.18, 'multiway': 0.23},
              'call_margin': 0.02,
              'large_bet_threshold': 0.55,
              'large_bet_extra_call_margin': 0.04,
              'river_extra_call_margin': 0.03,
              'repeat_call_extra_margin': 0.03,
              'repeat_call_max_extra_margin': 0.06,
              'raised_bet_min_equity': 0.75,
              'value_threshold': {'heads_up': 0.78, 'multiway': 0.84},
              'strong_value_threshold': 0.8,
              'value_bet_fractions': {'standard': 0.5, 'strong': 0.75},
              'bluff_threshold': 0.0,
              'bluff_bet_fractions': (0.25, 0.3333333333333333),
              'allow_multiway_bluffs': False,
              'equity_samples': {'flop': 12,
                                 'turn': 14,
                                 'discard': 14,
                                 'river': 16,
                                 'evaluation_budget': 160,
                                 'minimum': 6}},
 'shove_fold': {'enabled': True,
                'bubble_plus_one_players': 5,
                'open_max_bb': 10.0,
                'bubble_open_max_bb': 8.0,
                'short_handed_open_max_bb': 10.0,
                'facing_raise_max_bb': 8.0,
                'bubble_facing_raise_max_bb': 6.0,
                'short_stack_open_equity': {8: 0.59, 7: 0.59, 6: 0.58, 5: 0.57, 4: 0.57, 3: 0.56},
                'bubble_open_equity_floor': 0.52,
                'call_equity_discount': 0.14,
                'bubble_call_equity_discount': 0.18,
                'open_called_equity_discount': 0.1,
                'open_fold_probability': 0.48,
                'bubble_open_fold_probability': 0.56,
                'open_fold_probability_by_players': {8: 0.54,
                                                     7: 0.51,
                                                     6: 0.57,
                                                     5: 0.6,
                                                     4: 0.6,
                                                     3: 0.55,
                                                     2: 0.55},
                'ev_margin': 0.0,
                'bubble_ev_margin': 0.05,
                'open_ev_margin': 0.0,
                'bubble_open_ev_margin': 0.0},
 'safety': {'memory_limit': 12000}}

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


def _entry_equity(entry: dict[str, float], opponents: int) -> float | None:
    available = sorted(
        (int(key), float(value))
        for key, value in entry.items()
        if isinstance(value, (int, float))
    )
    if not available:
        return None
    target = max(1, min(7, int(opponents)))
    for count, value in available:
        if count == target:
            return value
    lower = [(count, value) for count, value in available if count < target]
    upper = [(count, value) for count, value in available if count > target]
    if not lower:
        return upper[0][1]
    if not upper:
        return lower[-1][1]
    low_count, low_value = lower[-1]
    high_count, high_value = upper[0]
    fraction = (target - low_count) / (high_count - low_count)
    return low_value + fraction * (high_value - low_value)


def _build_preflop_distributions() -> tuple[dict[int, dict[str, float]], dict[str, int]]:
    if not PREFLOP_TABLE:
        return {}, {}
    columns = {
        opponents: {
            key: value
            for key, entry in PREFLOP_TABLE.items()
            if (value := _entry_equity(entry, opponents)) is not None
        }
        for opponents in range(1, 8)
    }
    deck = tuple(rank + suit for rank in RANKS for suit in "cdhs")
    weights: dict[str, int] = {}
    for cards in combinations(deck, 3):
        key = hand_class(cards)
        weights[key] = weights.get(key, 0) + 1
    return columns, weights


PREFLOP_COLUMNS, PREFLOP_CLASS_WEIGHTS = _build_preflop_distributions()


def _build_weighted_distributions() -> dict[int, dict[str, object]]:
    distributions = {}
    for opponents, column in PREFLOP_COLUMNS.items():
        grouped: dict[float, int] = {}
        for key, value in column.items():
            weight = PREFLOP_CLASS_WEIGHTS.get(key, 0)
            if weight:
                grouped[value] = grouped.get(value, 0) + weight
        descending = sorted(grouped.items(), reverse=True)
        ascending = list(reversed(descending))
        total = sum(weight for _, weight in descending)
        desc_values, desc_cumulative, running = [], [], 0
        percentiles = {}
        for value, weight in descending:
            running += weight
            desc_values.append(value)
            desc_cumulative.append(running)
            percentiles[value] = running / total
        asc_values, asc_cumulative, running = [], [0], 0
        for value, weight in ascending:
            running += weight
            asc_values.append(value)
            asc_cumulative.append(running)
        distributions[opponents] = {
            "total": total,
            "descending_values": tuple(desc_values),
            "descending_cumulative": tuple(desc_cumulative),
            "ascending_values": tuple(asc_values),
            "ascending_cumulative": tuple(asc_cumulative),
            "percentiles": percentiles,
        }
    return distributions


PREFLOP_WEIGHTED_DISTRIBUTIONS = _build_weighted_distributions()


def _threshold_for_frequency(frequency: float, opponents: int) -> float:
    distribution = PREFLOP_WEIGHTED_DISTRIBUTIONS.get(opponents)
    if not distribution:
        return frequency
    total = distribution["total"]
    target_weight = max(1, min(total, round(total * frequency)))
    cumulative = distribution["descending_cumulative"]
    index = bisect_left(cumulative, target_weight)
    return distribution["descending_values"][min(index, len(cumulative) - 1)]


def _frequency_at_equity(equity: float, opponents: int) -> float:
    distribution = PREFLOP_WEIGHTED_DISTRIBUTIONS.get(opponents)
    if not distribution:
        return 0.0
    values = distribution["ascending_values"]
    cumulative = distribution["ascending_cumulative"]
    index = bisect_left(values, equity)
    below = cumulative[index]
    return (distribution["total"] - below) / distribution["total"]


def _calculate_preflop_equity_cutoff(heads_up_equity: float, opponents: int) -> float:
    """Translate a heads-up-equivalent cutoff to the same deal-weighted percentile."""
    if not PREFLOP_COLUMNS or not PREFLOP_CLASS_WEIGHTS:
        return heads_up_equity
    heads_up = PREFLOP_COLUMNS.get(1, {})
    relevant = [
        (key, weight)
        for key, weight in PREFLOP_CLASS_WEIGHTS.items()
        if key in heads_up
    ]
    total_weight = sum(weight for _, weight in relevant)
    target_weight = sum(
        weight for key, weight in relevant if heads_up[key] >= heads_up_equity
    )
    column = PREFLOP_COLUMNS.get(max(1, min(7, int(opponents))), {})
    values = sorted(
        ((column[key], weight) for key, weight in relevant if key in column),
        reverse=True,
    )
    if not values or target_weight <= 0:
        return float("inf")
    if target_weight >= total_weight:
        return float("-inf")
    included = 0
    for value, weight in values:
        included += weight
        if included >= target_weight:
            return value
    return values[-1][0]


def preflop_equity_for_frequency(frequency: float) -> float:
    """Return the heads-up lookup cutoff that admits the requested deal-weighted share."""
    if not PREFLOP_COLUMNS or not PREFLOP_CLASS_WEIGHTS:
        return 0.46
    values = sorted(
        (
            (PREFLOP_COLUMNS[1][key], weight)
            for key, weight in PREFLOP_CLASS_WEIGHTS.items()
            if key in PREFLOP_COLUMNS[1]
        ),
        reverse=True,
    )
    total_weight = sum(weight for _, weight in values)
    target_weight = max(1, min(total_weight, round(total_weight * frequency)))
    included = 0
    for value, weight in values:
        included += weight
        if included >= target_weight:
            return value
    return values[-1][0]


HU_SB_OPEN_CUTOFF = preflop_equity_for_frequency(
    CONFIG["preflop"]["heads_up_small_blind_open_frequency"]
)


def _build_preflop_cutoffs() -> dict[tuple[float, int], float]:
    targets = set(CONFIG["preflop"]["open_equity"].values())
    targets.update(CONFIG["preflop"]["open_equity_6_plus_by_position"].values())
    targets.update(CONFIG["shove_fold"]["short_stack_open_equity"].values())
    targets.update(
        CONFIG["preflop"][key]
        for key in ("call_equity", "three_bet_equity", "three_bet_call_equity")
    )
    targets.add(CONFIG["shove_fold"]["bubble_open_equity_floor"])
    targets.add(HU_SB_OPEN_CUTOFF)
    return {
        (round(target, 8), opponents): _calculate_preflop_equity_cutoff(target, opponents)
        for target in targets
        for opponents in range(1, 8)
    }


PREFLOP_CUTOFFS = _build_preflop_cutoffs()


def preflop_equity_cutoff(heads_up_equity: float, opponents: int) -> float:
    count = max(1, min(7, int(opponents)))
    key = (round(heads_up_equity, 8), count)
    if key in PREFLOP_CUTOFFS:
        return PREFLOP_CUTOFFS[key]
    return _calculate_preflop_equity_cutoff(heads_up_equity, count)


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
        equity = _entry_equity(entry, opponents)
        if equity is not None:
            return equity
    return fallback_preflop_equity(cards, opponents)


def discounted_preflop_equity(
    cards: tuple[str, ...], opponents: int, equity: float, discount: float
) -> float:
    """Apply a heads-up-unit risk discount, then map back to actual multiway share."""
    if discount <= 0 or not PREFLOP_WEIGHTED_DISTRIBUTIONS:
        return max(0.0, equity - discount)
    count = max(1, min(7, int(opponents)))
    class_key = hand_class(cards)
    frequency = PREFLOP_WEIGHTED_DISTRIBUTIONS[count]["percentiles"].get(equity)
    if frequency is None or class_key not in PREFLOP_COLUMNS[count]:
        return max(0.0, equity - discount)
    heads_up_equivalent = _threshold_for_frequency(frequency, 1)
    adjusted_frequency = _frequency_at_equity(heads_up_equivalent - discount, 1)
    return _threshold_for_frequency(adjusted_frequency, count)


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


def preflop_position_bucket(state: GameState) -> str:
    """Group a 6+ handed first-in seat by its current table position."""
    active = [
        seat.seat for seat in state.seats
        if seat.status in ("active", "all_in")
    ]
    posts = [event for event in state.history if event.kind == "blind"]
    posts.sort(key=lambda event: event.amount)
    small_blind = posts[0].seat if posts else None
    big_blind = posts[-1].seat if len(posts) > 1 else None
    if state.seat == state.button:
        return "button"
    if state.seat == small_blind:
        return "small_blind"
    if state.seat == big_blind:
        return "big_blind"
    if big_blind is None:
        offset = (state.seat - state.button) % max(1, len(state.seats))
        return "early" if offset <= 4 else "late"

    count = len(state.seats)
    early_order = sorted(
        (seat for seat in active if seat not in {state.button, small_blind, big_blind}),
        key=lambda seat: (seat - ((big_blind + 1) % count)) % count,
    )
    rank = early_order.index(state.seat) if state.seat in early_order else 0
    early_count = max(1, (len(active) - 3) // 2)
    if rank < early_count:
        return "early"
    if rank == len(early_order) - 1:
        return "late"
    return "middle"


def open_equity_target(state: GameState) -> float:
    targets = CONFIG["preflop"]["open_equity"]
    players = state.players_remaining
    if players == 2 and state.seat == state.button:
        return HU_SB_OPEN_CUTOFF
    if players >= 6:
        position_targets = CONFIG["preflop"]["open_equity_6_plus_by_position"]
        return position_targets[preflop_position_bucket(state)]
    if players <= 3:
        return targets["3"]
    if players <= 5:
        return targets["4_5"]
    return targets["6_plus"]


def open_equity_threshold(state: GameState, opponents: int | None = None) -> float:
    count = active_opponents(state) if opponents is None else opponents
    return preflop_equity_cutoff(open_equity_target(state), count)


def preflop_unopened(state: GameState) -> bool:
    """True until anyone voluntarily calls or raises; posted blinds do not count."""
    return not any(event.kind in ("call", "raise") for event in state.history)


def retained_cards(state: GameState) -> tuple[str, ...]:
    discarded = state.variant.get("discarded", ())
    if isinstance(discarded, str):
        discarded = (discarded,)
    removed = set(discarded) if isinstance(discarded, (list, tuple, set)) else set()
    kept = tuple(card for card in state.cards if card not in removed)
    return kept if len(kept) == 2 else state.cards


def preflop_action(state: GameState) -> Action:
    opponents = active_opponents(state)
    equity = preflop_equity(state.cards, opponents)
    raises = sum(event.kind == "raise" for event in state.history)
    bb = state.blinds.big_blind
    if preflop_unopened(state):
        if equity >= open_equity_threshold(state, opponents):
            return clamped_raise(state, CONFIG["preflop"]["open_size_bb"] * bb) or passive(state)
        if equity >= preflop_equity_cutoff(CONFIG['preflop']['limp_floor'], opponents) and state.can('call'):
            return Action.call()
        return passive(state)
    if state.to_call == 0:
        if equity >= open_equity_threshold(state, opponents):
            return clamped_raise(state, CONFIG["preflop"]["open_size_bb"] * bb) or passive(state)
        return passive(state)
    if raises and equity >= preflop_equity_cutoff(
        CONFIG["preflop"]["three_bet_equity"], opponents
    ):
        key = "three_bet_size_ip" if state.seat != state.button else "three_bet_size_oop"
        target = CONFIG["preflop"][key] * max(bb, state.to_call)
        return clamped_raise(state, target) or Action.call()
    threshold = (
        preflop_equity_cutoff(CONFIG["preflop"]["three_bet_call_equity"], opponents)
        if raises >= 2
        else preflop_equity_cutoff(CONFIG["preflop"]["call_equity"], opponents)
    )
    return Action.call() if equity >= threshold and state.can("call") else passive(state)


def postflop_bet_context(state: GameState) -> tuple[bool, float | None]:
    """Return whether an opponent reraised our street bet and its pot fraction."""
    start = 0
    for index, event in enumerate(state.history):
        if event.kind == "board":
            start = index + 1

    street = state.history[start:]
    bets: dict[int, float] = {}
    last_wager: tuple[int, float, float] | None = None
    raise_events: list[tuple[int, int]] = []
    for index, event in enumerate(street):
        if event.kind == "call":
            bets[event.seat] = bets.get(event.seat, 0.0) + float(event.amount or 0)
        elif event.kind == "raise":
            previous_max = max(bets.values(), default=0.0)
            previous_total = sum(bets.values())
            target = float(event.amount or 0)
            increment = max(0.0, target - previous_max)
            bets[event.seat] = target
            last_wager = (event.seat, increment, previous_total)
            raise_events.append((index, event.seat))

    facing_own_raise = bool(
        state.to_call
        and raise_events
        and raise_events[-1][1] != state.seat
        and any(seat == state.seat for _, seat in raise_events[:-1])
    )
    if last_wager is None:
        return facing_own_raise, None
    actor, increment, prior_total = last_wager
    street_total = sum(bets.values())
    pot_before = max(1.0, float(state.pot) - street_total + prior_total)
    return facing_own_raise, increment / pot_before


def prior_postflop_calls(state: GameState) -> int:
    board_seen = False
    calls = 0
    for event in state.history:
        if event.kind == "board":
            board_seen = True
        elif (
            board_seen
            and event.kind == "call"
            and event.seat == state.seat
            and (event.amount or 0) > 0
        ):
            calls += 1
    return calls


def postflop_action(state: GameState) -> Action:
    multiway = active_opponents(state) > 1
    mode = "multiway" if multiway else "heads_up"
    equity = postflop_equity(
        retained_cards(state), boards_from_state(state), active_opponents(state)
    )
    if state.to_call:
        raised_our_bet, bet_fraction = postflop_bet_context(state)
        settings = CONFIG["postflop"]
        if raised_our_bet and equity < settings["raised_bet_min_equity"]:
            return passive(state)
        required = state.to_call / max(1, state.pot + state.to_call)
        adjusted = (
            equity * settings["realization"][mode]
            - settings["equity_penalty"][mode]
        )
        extra_margin = 0.0
        if bet_fraction is not None and bet_fraction >= settings["large_bet_threshold"]:
            extra_margin += settings["large_bet_extra_call_margin"]
        if max(map(len, boards_from_state(state))) >= 5:
            extra_margin += settings["river_extra_call_margin"]
        extra_margin += min(
            settings["repeat_call_max_extra_margin"],
            prior_postflop_calls(state) * settings["repeat_call_extra_margin"],
        )
        if adjusted >= required + settings["call_margin"] + extra_margin and state.can("call"):
            return Action.call()
        return passive(state)
    if equity >= CONFIG["postflop"]["value_threshold"][mode]:
        fraction = (
            CONFIG["postflop"]["value_bet_fractions"]["strong"]
            if equity >= CONFIG["postflop"]["strong_value_threshold"]
            else CONFIG["postflop"]["value_bet_fractions"]["standard"]
        )
        return clamped_raise(
            state, state.pot * fraction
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


def call_equity_discount(state: GameState) -> float:
    if state.players_remaining == 2:
        return 0.0
    settings = CONFIG["shove_fold"]
    if state.players_remaining <= settings["bubble_plus_one_players"]:
        return settings["bubble_call_equity_discount"]
    return settings["call_equity_discount"]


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
    unopened = preflop_unopened(state)
    facing_raise = bool(state.to_call and not unopened)
    if facing_raise:
        max_bb = settings["bubble_facing_raise_max_bb" if bubble else "facing_raise_max_bb"]
    elif state.players_remaining <= 3:
        max_bb = settings["short_handed_open_max_bb"]
    else:
        max_bb = settings["bubble_open_max_bb" if bubble else "open_max_bb"]
    if (hero.stack + hero.bet) / big_blind > max_bb:
        return None

    opponents = active_opponents(state)
    # The opening floor ranks our hand against every live opponent. The EV
    # branches below model exactly one caller, so their showdown share is HU.
    equity = preflop_equity(state.cards, opponents)
    one_caller_equity = preflop_equity(state.cards, 1)
    heads_up = state.players_remaining == 2
    called_equity = max(
        0.0, min(1.0, one_caller_equity - call_equity_discount(state))
    )
    open_called_equity = max(
        0.0,
        min(
            1.0,
            one_caller_equity
            - (0.0 if heads_up else settings["open_called_equity_discount"]),
        ),
    )
    aggressor = _aggressor_index(state, hero_index)
    payouts = state.config.payouts
    if not payouts:
        return passive(state)

    cache: dict[tuple[float, ...], float] = {}

    def hero_icm(stacks: list[float]) -> float:
        if stacks[hero_index] <= 0:
            # The SDK ICM helper skips zero stacks. If this call busts us in a
            # three-player-or-smaller field, include the guaranteed finishing payout.
            place = state.players_remaining
            return float(payouts[place - 1]) if 1 < place <= len(payouts) else 0.0
        key = tuple(stacks)
        if key not in cache:
            cache[key] = poker_agent_sdk.icm(key, payouts)[hero_index]
        return cache[key]

    fold_ev = hero_icm(_stacks_after_fold(state, hero_index, aggressor))
    margin = 0.0 if heads_up else fold_ev * settings["bubble_ev_margin" if bubble else "ev_margin"]
    open_margin = 0.0 if heads_up else fold_ev * settings[
        "bubble_open_ev_margin" if bubble else "open_ev_margin"
    ]
    call_legal = state.can("call")
    raise_legal = state.can("raise")

    if not facing_raise:
        if raise_legal is None:
            return passive(state)
        target_floor = (
            open_equity_target(state)
            if heads_up
            else settings["short_stack_open_equity"].get(state.players_remaining)
        )
        if target_floor is None:
            target_floor = open_equity_target(state)
        total_hero_stack = hero.stack + hero.bet
        covers_everyone = all(
            total_hero_stack >= seat.stack + seat.bet
            for index, seat in enumerate(state.seats)
            if index != hero_index and seat.stack + seat.bet > 0
        )
        if bubble and covers_everyone:
            target_floor = min(target_floor, settings["bubble_open_equity_floor"])
        equity_floor = preflop_equity_cutoff(target_floor, opponents)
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
        fold_probability = settings["open_fold_probability_by_players"].get(
            state.players_remaining,
            max(0.10, base_fold - 0.05 * max(0, len(eligible_callers) - 1)),
        )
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
                open_called_equity * hero_icm(called_win)
                + (1.0 - open_called_equity) * hero_icm(called_loss)
            )
        )
        baseline_ev = (
            hero_icm(_stacks_if_check(state)) if state.can("check") else fold_ev
        )
        if shove_ev > baseline_ev + open_margin:
            return Action.raise_to(raise_legal.max_amount)
        if state.players_remaining == 2 and state.seat == state.button:
            return clamped_raise(
                state, CONFIG["preflop"]["open_size_bb"] * big_blind
            ) or passive(state)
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
