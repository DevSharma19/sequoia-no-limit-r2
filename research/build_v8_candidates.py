"""Generate controlled parameter candidates from the submitted R2-Loose-7."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import pprint
import shutil


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bots" / "R2-Loose-7"
OUTPUT = ROOT / "research" / "candidates" / "v8_candidates"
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

old_open = '''    if players <= 3:
        return targets["3"]
    if players <= 5:
        return targets["4_5"]'''
new_open = '''    if players == 5:
        return targets["5"]
    if players == 4:
        return targets["4"]
    if players <= 3:
        return targets["3"]'''

for name in ("position", "short", "combined"):
    values = copy.deepcopy(config)
    if name in ("position", "combined"):
        values["preflop"]["open_equity"]["5"] = .54
        values["preflop"]["open_equity"]["4"] = .52
        values["preflop"]["open_equity"]["3"] = .48
        values["preflop"]["open_equity_6_plus_by_position"]["small_blind"] = .47
        values["preflop"]["heads_up_small_blind_open_frequency"] = .80
    if name in ("short", "combined"):
        values["shove_fold"]["short_stack_open_equity"] = {
            n: round(value - .02, 3)
            for n, value in values["shove_fold"]["short_stack_open_equity"].items()
        }
        values["shove_fold"]["bubble_open_max_bb"] = 10.0
    content = prefix + "CONFIG = " + pprint.pformat(values, width=100, sort_dicts=False) + "\n" + suffix
    if name in ("position", "combined"):
        if old_open not in content:
            raise ValueError("Open target source moved")
        content = content.replace(old_open, new_open, 1)
    target = OUTPUT / name
    target.mkdir(parents=True, exist_ok=True)
    (target / "agent.py").write_text(content, encoding="utf-8")
    shutil.copy2(BASE / "preflop_table.json", target / "preflop_table.json")
    print(name, target)
