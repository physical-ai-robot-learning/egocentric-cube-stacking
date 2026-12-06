"""Reproduce the episode cohort and held-out reversal reported in the manuscript."""
import csv
import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    with (RESULTS / "episode_manifest.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    assert len({row["episode_id"] for row in episodes}) == len(episodes)
    counts = Counter((row["order"], row["split"]) for row in episodes)
    print("order   recorded   train   validation   excluded")
    for order in sorted({row["order"] for row in episodes}):
        groups = [counts[order, split] for split in ("train", "val", "")]
        print(order, sum(groups), *groups, sep="    ")
    evaluation = json.loads((RESULTS / "eval" / "300000.json").read_text())
    print("population  arms  median_TCP_mm  model_joint_MAE_deg  hold_joint_MAE_deg")
    for population in ("all_samples", "motion_tcp", "motion_joint"):
        record = evaluation[population]["k30"]
        print(population, record["n"], round(record["fk_mm_p50"], 2),
              round(record["joint_mae_deg"], 2), round(record["zero_action_mae_deg"], 2))
    # Earlier checkpoints store the gated results in a separate evaluation file.
    reversals = 0
    improvements = []
    for step in range(10_000, 300_001, 10_000):
        filename = f"{step:06d}.json"
        record = json.loads((RESULTS / "eval" / filename).read_text())
        gated = record if "motion_tcp" in record else json.loads(
            (RESULTS / "eval_gated" / filename).read_text()
        )
        assert record["checkpoint"] == gated["checkpoint"] and record["samples"] == gated["samples"] == 399
        population = record["k30"]
        moving = gated["motion_tcp"]["k30"]
        assert moving["n"] == 187 and population["zero_action_mae_deg"] > 0
        gain = 100 * (1 - moving["joint_mae_deg"] / moving["zero_action_mae_deg"])
        improvements.append(gain)
        if gain > 0 and population["joint_mae_deg"] > population["zero_action_mae_deg"]:
            reversals += 1
    print(f"Ranking reversal: {reversals}/{len(improvements)} saved policies")
    print(f"Moving-arm error reduction range: {min(improvements):.1f}% to {max(improvements):.1f}%")

    retarget = json.loads((RESULTS / "retarget_v2" / "compare_R30_heldout.json").read_text())
    task_relative = retarget["tr"]
    matched = task_relative["v2"]
    print("task-relative retargeting: candidate segments, retained, recovered, lost")
    print(task_relative["segments"], matched["both"], matched["only_v2"], matched["only_v1"])
    ratios = json.loads((RESULTS / "v4" / "r30_ablation_summary.json").read_text())
    print("training window   100k / scratch   300k / scratch")
    for window, values in ratios["ratio_vs_scratch"].items():
        print(window, values["ego100k"], values["ego300k"])


if __name__ == "__main__":
    main()
