"""Compare executed control trajectories with the demonstrated envelope for each joint."""
import json
import numpy as np
from .round2 import CAP, DATA, RUN


def actions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    q = np.array([r["joint_pos"] for r in rows])
    u = np.array([r["joint_target_applied"] for r in rows])
    return (u[1:,:7] - q[:-1,:7]) / CAP, u[:,7] > .02


def main():
    train = []
    transitions = []
    closed = []
    for entry in json.loads((DATA / "index.json").read_text()):
        if entry["split"] == "train" and entry["cohort"] == "demonstration" and entry["result"]["success"]:
            a, aperture = actions(DATA / entry["path"] / "trajectory.jsonl")
            train.append(a)
            closed.append(float((~aperture).mean()))
            transitions.append(int(np.count_nonzero(np.diff(aperture))))
    train = np.concatenate(train)
    low, high = np.quantile(train, [.005, .995], axis=0)
    report = {"training_clean_episodes":len(transitions), "train_joint_marginal_quantiles":[.005,.995],
              "train_fraction_outside":float(np.mean((train<low)|(train>high))),
              "train_median_closed_fraction":float(np.median(closed)),
              "train_gripper_switches_range":[min(transitions),max(transitions)], "validation":{}}
    for root in sorted(RUN.glob("*/validation/summary.json")):
        rows = []
        for path in sorted(root.parent.glob("*/trajectory.jsonl")):
            a, aperture = actions(path)
            rows.append(dict(layout=path.parent.name, fraction_joint_values_outside=float(np.mean((a<low)|(a>high))),
                             gripper_switches=int(np.count_nonzero(np.diff(aperture))), closed_fraction=float((~aperture).mean())))
        report["validation"][root.parent.parent.name]=dict(mean_fraction_joint_values_outside=float(np.mean([r["fraction_joint_values_outside"] for r in rows])),
            always_open_layouts=sum(r["closed_fraction"] == 0 for r in rows), median_gripper_switches=float(np.median([r["gripper_switches"] for r in rows])),individual=rows)
    (RUN/"action_diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
