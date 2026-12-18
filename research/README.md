# Opponent modeling and parameter tuning

R2-Loose-8 and R2-Loose-9 came out of this pipeline. It doesn't just guess at strategy changes. It:
1. measures how the real field played,
2. builds simulated opponents that play the same way, and
3. tests parameter changes against those opponents with matched seeds.

```
practice tournament hands ──► profile ──► cluster ──► build proxies ──► calibrate
                                                              │
                         R2-Loose-7 ──► build candidates ─────┴──► sweep ──► R2-Loose-8 / 9
```

## 1. Profile the field: `profile_practice8.py`
Reads a practice tournament's full hand history: 10,000 tables, about 1.44M hands, 111 teams. For each team it computes the rates it actually chose to play: VPIP, PFR, first-in open rate, calling a raise, short-stack opens, postflop betting, calling a bet, and the median bet size as a fraction of the pot. Hidden cards are never guessed.

## 2. Cluster into archetypes: `cluster_practice8.py`
Clips and standardizes 8 behavior features, then runs K-Means for k = 3–6, scoring each result by **silhouette**. Any result with a cluster of fewer than 5 teams is rejected: a rare outlier is worth auditing but isn't a type worth simulating. It picks k = 3 (silhouette 0.205). Output: [`results/practice8_opponent_types.json`](results/practice8_opponent_types.json).

| Archetype | Teams | VPIP | PFR | Open | Short-stack open | Postflop bet | Calls a bet |
|---|---|---|---|---|---|---|---|
| `wide_aggressive` | 66 | 0.29 | 0.25 | 0.36 | 0.53 | 0.62 | 0.56 |
| `balanced_caller` | 30 | 0.25 | 0.19 | 0.30 | 0.42 | 0.51 | 0.56 |
| `tight_passive` | 15 | 0.20 | 0.08 | 0.08 | 0.10 | 0.28 | 0.69 |

The full clustering output names real teams, so the script writes it to the git-ignored `data/` folder. It publishes a separate copy with only the totals and median stats for each cluster.

## 3. Build opponent proxies: `build_opponent_proxies.py`
Creates three simulated bots in [`opponent_proxies/`](opponent_proxies), one for each archetype. Each starts from the R2-Loose-7 code, so legal actions and discards are handled correctly. Each then gets its own preflop and postflop settings, chosen to reproduce its cluster's median stats. Each proxy's `proxy.json` holds the target stats it was tuned toward and the settings that were used. These are **models of play styles**, not copies of any real team's bot.

## 4. Calibrate: `results/proxy_calibration*_profiles.json`
Three calibration rounds. Each runs a local tournament of about 100 tables and 17k hands: R2-Loose-7 against 7 proxy seats (4 wide-aggressive, 2 balanced-caller, 1 tight-passive, roughly the real field's mix). Each round runs the same profiler from step 1 on the simulated hands, so every proxy's measured stats can be checked directly against its cluster's target stats. Each file also records R2-Loose-7's average points and finishing places against the proxy field.

## 5. Sweep candidates: `build_v8_candidates.py`, `run_v8_sweep.py`
`build_v8_candidates.py` edits R2-Loose-7's `CONFIG` through Python's AST to make controlled versions in [`candidates/`](candidates):
- `position`: separate open cutoffs for 3-, 4- and 5-handed tables, a wider small-blind open (0.49 → 0.47), and a heads-up small-blind open frequency of 0.80
- `short`: short-stack open floors 0.02 lower, and the bubble open-shove range raised to 10 BB
- `combined`: both changes

`run_v8_sweep.py` plays each candidate and the baseline against the same proxy field with the **same seeds**, so differences come from the strategy and not the cards. It records average tournament points and failed decisions. `position` was submitted as R2-Loose-8. A follow-up candidate, `v9_candidates/sb46`, widened the small-blind open one more step (0.47 → 0.46) and was submitted as R2-Loose-9. Both files are identical to the submitted bots.

## Field audits
- `audit_practice8_preflop.py` → [`results/audit_practice8_preflop.txt`](results/audit_practice8_preflop.txt): first-in raise rates and points per hand for R2 vs. the field, by table size and stack depth. For example, at 8-handed with ≤5 BB, R2 opened 3% vs. the field's 26%. Results like this showed where R2 was too tight when short-stacked.
- `compare_practice8_field.py`, `analyze_r2_loose5.py`, `compare_r2_loose5_field.py`, `open_ranges_r2_loose5.py`, `shallow_r2_loose5.py`: similar comparisons on R2-Loose-5's hand history, which led to R2-Loose-6 and R2-Loose-7.

## Running it
Raw hand histories aren't published, because they're large and contain other teams' play. To rerun the scripts, put them in the repo's git-ignored `data/` folder:

| File | Used by |
|---|---|
| `data/practice8-hands.jsonl.gz` | profile, audit, compare_practice8 |
| `data/hands-first-1000.jsonl.gz` | the `*_r2_loose5.py` scripts, `bots/*/analyze_hands.py` |

```bash
python research/profile_practice8.py       # -> data/practice8_profiles.json
python research/cluster_practice8.py       # -> results/practice8_opponent_types.json
python research/build_opponent_proxies.py  # -> opponent_proxies/  (works from the committed results)
python research/build_v8_candidates.py     # -> candidates/v8_candidates/
STARTER_KIT=/path/to/starter-kit python research/run_v8_sweep.py 200 4422
```

`build_opponent_proxies.py` and `build_v8_candidates.py` run with only what's in the repo, and they reproduce the committed proxies and candidates exactly. `run_v8_sweep.py` needs the tournament starter kit's `poker-agent` simulator.
