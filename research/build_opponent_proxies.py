"""Build simple simulation opponents centered on practice 8 cluster medians.

They share legal-action and discard handling with R2-Loose-7. Their policy
parameters approximate observed type-level rates; they are not the real bots.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import pprint
import shutil


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bots" / "R2-Loose-7"
OUTPUT = ROOT / "research" / "opponent_proxies"
TYPES = json.loads((ROOT / "research" / "results" / "practice8_opponent_types.json").read_text())

source = (BASE / "agent.py").read_text(encoding="utf-8")
tree = ast.parse(source)
node = next(
    n for n in tree.body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in n.targets)
)
config = eval(compile(ast.Expression(node.value), "<config>", "eval"), {"__builtins__": {}})
lines = source.splitlines(keepends=True)
prefix = "".join(lines[: node.lineno - 1])
suffix = "".join(lines[node.end_lineno :])

specs = {
    0: {
        "name": "wide_aggressive",
        "six_plus": {"early": .55, "middle": .53, "late": .51, "button": .50, "small_blind": .48, "big_blind": .50},
        "open_4_5": .48, "open_3": .46,
        "short": {8: .49, 7: .48, 6: .47, 5: .46, 4: .46, 3: .45},
        "call_equity": .58, "three_bet_equity": .64,
        "hu_penalty": .14, "multi_penalty": .18,
        "hu_realization": .82, "multi_realization": .72,
        "hu_value": .63, "multi_value": .72,
        "bluff": .45, "standard_bet": .50,
    },
    1: {
        "name": "tight_passive",
        "six_plus": {"early": .65, "middle": .62, "late": .60, "button": .58, "small_blind": .57, "big_blind": .58},
        "open_4_5": .56, "open_3": .54,
        "short": {8: .59, 7: .59, 6: .58, 5: .57, 4: .57, 3: .56},
        "call_equity": .58, "three_bet_equity": .75,
        "hu_penalty": .18, "multi_penalty": .23,
        "hu_realization": .90, "multi_realization": .80,
        "hu_value": .78, "multi_value": .84,
        "bluff": 0.0, "standard_bet": .50,
        "limp_floor": .55,
    },
    2: {
        "name": "balanced_caller",
        "six_plus": {"early": .58, "middle": .55, "late": .53, "button": .51, "small_blind": .49, "big_blind": .51},
        "open_4_5": .50, "open_3": .49,
        "short": {8: .53, 7: .52, 6: .52, 5: .50, 4: .50, 3: .49},
        "call_equity": .56, "three_bet_equity": .68,
        "hu_penalty": .15, "multi_penalty": .19,
        "hu_realization": .82, "multi_realization": .72,
        "hu_value": .66, "multi_value": .74,
        "bluff": .38, "standard_bet": .63,
    },
}

for cluster in TYPES["types"]:
    spec = specs[cluster["cluster"]]
    values = copy.deepcopy(config)
    values["shove_fold"]["short_stack_open_equity"] = spec["short"]
    values["preflop"]["open_equity_6_plus_by_position"] = spec["six_plus"]
    values["preflop"]["open_equity"]["4_5"] = spec["open_4_5"]
    values["preflop"]["open_equity"]["3"] = spec["open_3"]
    values["preflop"]["call_equity"] = spec["call_equity"]
    values["preflop"]["three_bet_equity"] = spec["three_bet_equity"]
    values["postflop"]["equity_penalty"] = {"heads_up": spec["hu_penalty"], "multiway": spec["multi_penalty"]}
    values["postflop"]["realization"] = {"heads_up": spec["hu_realization"], "multiway": spec["multi_realization"]}
    values["postflop"]["value_threshold"] = {"heads_up": spec["hu_value"], "multiway": spec["multi_value"]}
    values["postflop"]["bluff_threshold"] = spec["bluff"]
    values["postflop"]["value_bet_fractions"]["standard"] = spec["standard_bet"]
    if "limp_floor" in spec:
        values["preflop"]["limp_floor"] = spec["limp_floor"]
    result = prefix + "CONFIG = " + pprint.pformat(values, width=100, sort_dicts=False) + "\n" + suffix
    if "limp_floor" in spec:
        result = result.replace(
            "        return passive(state)\n    if state.to_call == 0:",
            "        if equity >= preflop_equity_cutoff(CONFIG['preflop']['limp_floor'], opponents) and state.can('call'):\n"
            "            return Action.call()\n"
            "        return passive(state)\n    if state.to_call == 0:",
            1,
        )
    target = OUTPUT / spec["name"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "agent.py").write_text(result, encoding="utf-8")
    shutil.copy2(BASE / "preflop_table.json", target / "preflop_table.json")
    (target / "proxy.json").write_text(json.dumps({"cluster": cluster["cluster"], "target_medians": cluster["median"], "parameters": spec}, indent=2), encoding="utf-8")
    print(spec["name"], "cluster", cluster["cluster"], "teams", cluster["teams"])
