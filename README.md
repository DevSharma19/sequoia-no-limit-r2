# R2: Poker Bots for Sequoia No Limit 2026

These are the poker bots I built for **Sequoia Capital's No Limit 2026** bot tournament. R2 is the bot's name. I submitted 8 versions during the event. Each one changed the strategy based on what the previous version's hand histories and my local simulations showed.

The tournament used a no-limit hold'em variant. There was a **discard phase**, where you keep 2 of your dealt hole cards, and some hands had **two boards**. Many bots played at multi-table tables until one was left, so stack depth and bubble pressure mattered a lot.

## How R2 decides

Each version is one self-contained `agent.py` with a `preflop_table.json` lookup table. All tunable parameters sit in a single `CONFIG` block at the top of the file.

| Part | What it does |
|---|---|
| **Preflop equity table** | Looks up precomputed equity by hand class and number of opponents. From R2-Shove-4 on, heads-up cutoffs map to the matching *deal-weighted percentile* for any table size, so one threshold covers every table size. |
| **Discard phase** | Runs a Monte Carlo simulation (`eval7`) over every possible kept pair against both boards and keeps the pair with the highest equity. Opponents' discards are modeled with a heuristic. |
| **Postflop** | Monte Carlo equity, discounted by a realization factor and an equity penalty, compared with pot odds. Bigger bets, river bets, repeated calls and raises on our bets all require extra margin. Value bets come in two sizes. The number of samples has a fixed evaluation budget so the bot answers in time. |
| **Short-stack shove/fold** | Below a set stack depth, R2 scores fold, call and shove by **ICM prize equity** and picks the best. Ranges tighten near the bubble. |
| **Stateless design** | The platform can send any turn to any copy of the bot, so R2 keeps nothing in globals. Per-table memory is passed in and returned as JSON, and bad input is handled safely. |

## Version history

| Version | Main change |
|---|---|
| [`R2-Pre-2`](bots/R2-Pre-2) | Baseline: preflop table, Monte Carlo discard and postflop equity, fixed open/call/3-bet thresholds. Includes a latency benchmark. |
| [`R2-Shove-3`](bots/R2-Shove-3) | Adds the **ICM-based short-stack shove/fold module** and separate settings for the bubble. |
| [`R2-Shove-4`](bots/R2-Shove-4) | Opening thresholds now **depend on table size**, using deal-weighted percentile mapping. Adds a heads-up small-blind open frequency and retunes the shove/fold discounts. |
| [`R2-Loose-5`](bots/R2-Loose-5) | **Looser opening ranges** after reviewing hand histories. Call and 3-bet cutoffs also scale with the number of opponents. Adds a first-in check that ignores posted blinds. |
| [`R2-Loose-6`](bots/R2-Loose-6) | **Opening ranges by position** at 6+ handed tables. Postflop play is more careful: extra margin for large bets, river bets, and raises on our bets. Value bets come in two sizes. |
| [`R2-Loose-7`](bots/R2-Loose-7) | Requires more equity to call on later streets after earlier calls. Shove/fold uses equity floors by players remaining, fold probabilities by player count, and a discount when an open gets called. |
| [`R2-Loose-8`](bots/R2-Loose-8) | Won a **matched-seed simulation sweep against opponent proxies modeled from the field** (see [`research/`](research)). Adds separate open cutoffs for 3-, 4- and 5-handed tables and a wider small-blind range. |
| [`R2-Loose-9`](bots/R2-Loose-9) | Final version: one more small-blind adjustment (0.47 → 0.46), chosen from the v9 candidate sweep. |

Some version folders also include the support tools I wrote for them:
- `verify_policy.py`: checks the policy offline with stub SDK classes, so it runs without the tournament SDK.
- `measure_preflop.py`: preflop self-play simulation that measures how often the bot opens and calls.
- `analyze_hands.py`: summarizes a gzipped tournament hand history.
- `benchmark.py`: measures how long the equity code takes.

## Research pipeline ([`research/`](research))

I used this data-driven process to tune the later versions. The [research README](research/README.md) explains it in detail, with the cluster stats and calibration results.

1. **Profile the field.** `profile_practice8.py` and `compare_practice8_field.py` measure each team's VPIP, PFR, open, call and postflop betting rates from a practice tournament's hand history.
2. **Cluster opponents.** `cluster_practice8.py` runs K-Means, chosen by silhouette score, to group 111 teams into 3 archetypes, and records the median stats for each group.
3. **Build and calibrate opponent proxies.** `build_opponent_proxies.py` makes simulated bots (`wide_aggressive`, `balanced_caller`, `tight_passive`) tuned to match those medians. Three calibration runs (`results/proxy_calibration*_profiles.json`) compare the proxies' measured stats with the targets.
4. **Sweep candidates.** `build_v8_candidates.py` creates controlled parameter changes (`candidates/`), and `run_v8_sweep.py` runs local tournaments with matched seeds against the proxies.
5. **Audit results.** `audit_practice8_preflop.py` ([output](research/results/audit_practice8_preflop.txt)), `analyze_r2_loose5.py`, `open_ranges_r2_loose5.py` and `shallow_r2_loose5.py` check how R2 played compared with the field.

The raw tournament hand histories are not included because they are large and contain other teams' play. Scripts that read them expect files in the git-ignored `data/` folder; the research README lists which files.

## Running

The bots use the tournament's `poker_agent_sdk`, which comes with the official starter kit, plus `eval7`:

```bash
pip install eval7
python bots/R2-Loose-5/verify_policy.py   # offline policy check, no SDK needed
```

Built with OpenAI Codex as a coding assistant.
