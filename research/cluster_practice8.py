"""Cluster opponent teams on observed decisions; output median archetypes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
data = json.loads((ROOT / "data" / "practice8_profiles.json").read_text(encoding="utf-8"))
profiles = [
    p for p in data["profiles"]
    if p["entry_id"] != data["hero_id"] and p["dealt"] >= 1000
]
features = [
    "vpip", "pfr", "open", "call_raise", "short_open",
    "post_bet", "post_call_facing", "bet_fraction_median",
]
array = np.array([[p[feature] or 0.0 for feature in features] for p in profiles])
# A handful of bots shove nearly every hand or use extreme bet sizes. Keep
# their identities for reporting without letting them define all centroids.
low = np.quantile(array, 0.05, axis=0)
high = np.quantile(array, 0.95, axis=0)
array = np.clip(array, low, high)
scaler = StandardScaler()
standardized = scaler.fit_transform(array)

models = []
for k in (3, 4, 5, 6):
    model = KMeans(n_clusters=k, random_state=42, n_init=25)
    labels = model.fit_predict(standardized)
    sizes = np.bincount(labels, minlength=k)
    quality = float(silhouette_score(standardized, labels))
    models.append((k, quality, int(sizes.min()), model))

# A rare outlier is useful to audit, but not a representative type to simulate.
eligible = [row for row in models if row[2] >= 5]
chosen = max(eligible or models, key=lambda row: row[1])
k, quality, _, model = chosen
labels = model.labels_

types = []
for cluster in range(k):
    members = [profiles[i] for i in range(len(profiles)) if labels[i] == cluster]
    center = model.cluster_centers_[cluster]
    local_indices = [i for i in range(len(profiles)) if labels[i] == cluster]
    closest = sorted(
        local_indices,
        key=lambda i: float(np.linalg.norm(standardized[i] - center)),
    )[:5]
    median = {
        feature: float(np.median([member[feature] or 0.0 for member in members]))
        for feature in features
    }
    types.append({
        "cluster": cluster,
        "teams": len(members),
        "dealt": sum(member["dealt"] for member in members),
        "median": median,
        "examples": [profiles[i]["team_name"] for i in closest],
        "member_ids": [member["entry_id"] for member in members],
    })

output = {
    "source": data["source"],
    "team_count": len(profiles),
    "features": features,
    "candidate_k": [
        {"k": n, "silhouette": round(score, 4), "smallest_cluster": smallest}
        for n, score, smallest, _ in models
    ],
    "chosen_k": k,
    "silhouette": quality,
    "types": types,
}
# The full output names real teams, so it stays in the git-ignored data/ folder.
(ROOT / "data" / "practice8_opponent_types.json").write_text(
    json.dumps(output, indent=2), encoding="utf-8"
)
# The published copy keeps only aggregate cluster statistics.
public = {**output, "types": [
    {key: value for key, value in item.items() if key not in ("examples", "member_ids")}
    for item in types
]}
(RESULTS / "practice8_opponent_types.json").write_text(
    json.dumps(public, indent=2), encoding="utf-8"
)
print("chosen", k, "silhouette", round(quality, 3))
for item in output["candidate_k"]:
    print(item)
for item in types:
    print(item["cluster"], "teams", item["teams"], "dealt", item["dealt"])
    print({key: round(value, 3) for key, value in item["median"].items()})
    print("examples", ", ".join(item["examples"]))
