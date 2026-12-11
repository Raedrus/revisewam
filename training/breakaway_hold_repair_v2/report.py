"""Render the results reached by the precommitted four-hold run."""
from .common import OUT, SEEDS, log, read, seal, write

RESULTS = OUT / "results"
ARMS = ("rvq", "vq-expanded", "prev-vq", "original")
CELL_NAMES = ("OI/free", "OI/far", "OI/close", "IO/free", "IO/far", "IO/close")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return [line(headers), line(["---"] * len(headers)), *map(line, rows), ""]


def fmt(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def physical(extra, dev):
    rows = []
    for i, block in enumerate(dev["blocks"], 1):
        match = sum(row["comparable"] for row in block["arrival_matching"].values())
        rows.append([i, f"{match}/4", *[" / ".join(block["outcomes"][s][str(h)] for h in (-34, -12, 12, 32))
                                        for s in ("OI", "IO")], "Pass" if block["physical_support"] else "Fail"])
    return [
        "## Stage 2 · Prepared holds", "",
        f"Extra training arrived {extra['arrived']}/32 with {extra['readable']}/32 readable. Across the extra trials, "
        f"{sum(v['label'] == 'missed' for v in extra['trials'])}/32 were visually classified as missed. "
        f"Development arrived {dev['arrived']}/32 with {dev['readable']}/32 readable. "
        f"The physical pattern passed in {dev['physical_blocks']}/4 development blocks.", "",
        *table(["Block", "Comparable pairs", "OI · −34/−12/+12/+32", "IO · −34/−12/+12/+32", "Support"], rows),
        "[Extra training and review receipt](extra_train.json) · [Development and review receipt](dev_4hold.json)", "",
    ]


def downstream(data):
    rows = []
    for arm in ("rvq", "vq-expanded", "nest-only", "prev-vq"):
        for seed in SEEDS:
            m = data["arms"][arm][str(seed)]
            rows.append([arm, seed, m["step"], f"{m['full_4hold_passes']}/4", f"{m['pair_reversals']}/4",
                         fmt(m["old_dev_brier"], 4), fmt(m["new_development"]["brier"], 4),
                         fmt(m["mean_brier"], 4), fmt(m["min_L2_minus34_vs_minus12"])])
    return [
        "## Stage 3 · R/V/Q training", "",
        f"Gate passed for {len(data['passing_seeds'])}/3 repaired seeds. Pool B comprised 192 training trials "
        "(96 original, 64 inherited 24/35 mm, 32 added extremes), 48 original development trials, "
        "and 32 fresh four-hold development trials. The three fitted arms used identical draws and frozen "
        "base-model tensors. RVQ used two wrist views for its augmentation loss. The controls used frozen codes "
        "from the unaugmented wrist and an augmented nest crop. The fitted nest-only arm had exact within-nest "
        "ties at each evaluation step.", "",
        *table(["Arm", "Seed", "Step", "Four holds", "Two-hold reversal", "Original Brier", "New Brier",
                "Mean Brier", "Min R distance"], rows),
        "[Checkpoint selection and all four-hold margins](dev-downstream.json)", "",
    ]


def adapter(data):
    rows = []
    for seed, r in data["seeds"].items():
        rows.append([seed, fmt(r["arr_mse"], 4), fmt(r["arr_cos"], 4), fmt(r["lift_to_arr_cos"], 4),
                     fmt(r["predicted_stop_close_l2"]), fmt(r["observed_stop_close_l2"])])
    per_cell = [(cell["condition"], cell["command"]) for cell in data["seeds"]["0"]["per_cell"]]
    means = [{(cell["condition"], cell["command"]): cell["mean_l2"] for cell in r["per_cell"]}
             for r in data["seeds"].values()]
    return [
        "## Stage 4 · Rack-free G distillation", "",
        f"Gate passed for {len(data['passing_seeds'])}/3 repaired seeds on the 144/36 Pool A split. "
        "Close-stop separation compares −12 and +12 mm in four pairs matched by held-out session and side. "
        "The original Pool A command trials within a pair have different reset jitter.", "",
        *table(["Seed", "Arrival MSE", "Arrival cosine", "Lift-to-arrival cosine",
                "Close predicted L2", "Close observed L2"], rows),
        *table(["Condition", "Command (mm)", "Mean arrival L2 · seed 0", "Seed 1", "Seed 2"],
               ([condition, command, *[fmt(s[(condition, command)]) for s in means]] for condition, command in per_cell)),
        "[Pool A validation and per-pair details](adapter-val.json)", "",
    ]


def pickup(data):
    rows, decisions, gate, paired = [], [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            r = data["seeds"][str(seed)]
            m = r["methods"][arm]
            w = m["forecast"]["weighted"]
            s = m["forecast"]["seat"]
            rows.append([arm, seed, f"{w['overall']['seats']}/24", f"{s['overall']['seats']}/24",
                         fmt(w["overall"]["brier"]), fmt(s["overall"]["brier"]),
                         fmt(w["cells"]["OI/close"]["median_margin"]), fmt(w["io_free_far"]["median_margin"])])
            for point in ("forecast", "observed_arrival"):
                for mode in ("weighted", "seat"):
                    row = m[point][mode]
                    cells = row["cells"]
                    decisions.append([arm, seed, point, mode,
                                      *[f"{cells[key]['seats']}/4 ({fmt(cells[key]['median_margin'])})"
                                        for key in CELL_NAMES],
                                      f"{row['overall']['seats']}/24",
                                      f"{fmt(row['overall']['brier'])} ({row['overall']['brier_n']})"])
            if arm == "rvq":
                gate.append([seed, *["Pass" if check else "Fail" for check in r["primary_checks"].values()],
                             "Pass" if r["passed"] else "Fail"])
                for other, counts in r["paired"].items():
                    paired.append([seed, other, *[counts[key] for key in ("gains", "losses", "ties", "unresolved")]])
    for c, r in data["constants"].items():
        name = f"Fixed {int(c):+d} mm"
        rows.append([name, "—", f"{r['overall']['seats']}/24", "—", fmt(r["overall"]["brier"]), "—",
                     fmt(r["cells"]["OI/close"]["median_margin"]), fmt(r["io_free_far"]["median_margin"])])
        decisions.append([name, "—", "fixed", "fixed",
                          *[f"{r['cells'][key]['seats']}/4 ({fmt(r['cells'][key]['median_margin'])})"
                            for key in CELL_NAMES],
                          f"{r['overall']['seats']}/24", f"{fmt(r['overall']['brier'])} ({r['overall']['brier_n']})"])
    output = [
        "## Stage 5 · Paired pre-pickup evaluation", "",
        f"{len(data['passing_seeds'])}/3 repaired seeds passed the primary gate. "
        f"All 24 starts were captured before sealing decisions. The 72 branches then ran with "
        f"{data['readable_branches']}/72 readable outcomes. Selecting any seated executed branch gives an "
        f"oracle ceiling of {data['best_executed']}/24.", "",
        "The primary policy maximizes forecast P(lift) × P(arrival) × P(seat). The IO free/far "
        "margin gate uses the pooled median across those two cells. Greedy seat-only and rankings based "
        "on recorded arrival observations are diagnostics. Observed-arrival choices require an arrival observation "
        "for every command in the scene. The Brier rows show readable branch counts in the detailed table. "
        "Fixed-command Brier uses a deterministic 1 for the chosen command and 0 for the others.", "",
        *table(["Policy", "Seed", "Weighted seats", "Seat-only seats", "Weighted Brier", "Seat Brier",
                "OI close margin", "IO free/far margin"], rows),
        *table(["Seed", "≥20 seats", "Above fixed +12", "Above prev-vq", "All 6 ≥3/4",
                "OI close ≥.25", "IO free/far ≥.25", "Gate"], gate),
        *table(["Seed", "RVQ comparator", "Gains", "Losses", "Ties", "Unresolved"], paired),
        "### Six-cell breakdown", "",
        "Each cell shows seats out of four and the median selected-branch score minus the highest-scored "
        "missed branch. A dash marks an undefined margin. If the selected branch missed, it is eligible "
        "as the highest-scored miss.", "",
        *table(["Policy", "Seed", "Inputs", "Score", *CELL_NAMES, "All seats", "Branch Brier (n)"], decisions),
    ]
    depth_file = RESULTS / "arrival-depth.json"
    depth = read(depth_file) if depth_file.exists() else {}
    diagnostic = []
    for scene in sorted(data["scenes"].values(), key=lambda row: (row["setting"], row["reset"])):
        if scene["pickup_condition"] != "close":
            continue
        out = scene["outcomes"]["32"]
        rgb = out.get("arrival_rgb_diagnostic", {})
        z = depth.get(scene["scene_id"]) or {}
        for seed in SEEDS:
            info = scene["seeds"][str(seed)]["scores"]
            diagnostic.append([scene["setting"], scene["reset"] + 1, seed, out["label"],
                               fmt(rgb.get("held_offset_mm")), rgb.get("top_y", "—"), fmt(z.get("depth_mm"), 2),
                               *[fmt(info[arm]["forecast"]["seat"]["32"]) for arm in ARMS],
                               fmt(info["rvq"]["forecast"]["weighted"]["32"]),
                               fmt(info["rvq"]["observed_arrival"]["seat"].get("32"))])
    output += [
        "### Close-stop +32 mm diagnostic", "",
        "The RGB-derived holding-offset estimate and tab top row are measured after arrival. "
        "Depth is a two-edge RGB projection estimate relative to the tool tip. Crop position can vary with depth "
        "inside the fingers and longitudinal offset. All three fields are diagnostics.", "",
        *table(["Setting", "Reset", "Seed", "Result", "Hold (mm)", "Top (px)", "Depth (mm)", "RVQ forecast seat",
                "VQ-expanded forecast seat", "Prev-VQ forecast seat", "Original forecast seat",
                "RVQ forecast weighted", "RVQ observed seat"], diagnostic),
        "[Per-scene scores and choices](prepickup.json) · [Choice seal](../prepickup/decisions.sha256.json) · "
        "[Blind review receipt](../prepickup/scoring/review-receipt.json)", "",
    ]
    interpretation = RESULTS / "prepickup-interpretation.md"
    if interpretation.exists():
        output[4:4] = [interpretation.read_text().strip(), ""]
    return output


def report():
    docs = {name: read(RESULTS / f"{name}.json") for name in
            ("extra_train", "dev_4hold", "dev-downstream", "adapter-val", "prepickup")
            if (RESULTS / f"{name}.json").exists()}
    stage, passed = 1, (OUT / "precommit.json").exists()
    for i, names in enumerate((("extra_train", "dev_4hold"), ("dev-downstream",), ("adapter-val",), ("prepickup",)), 2):
        if all(name in docs for name in names):
            stage, passed = i, all(docs[name]["passed"] for name in names)
    lines = [
        "# Four-hold breakaway repair v2", "",
        f"**Stage {stage} completed.**"
        + f" **Gate {'passed' if passed else 'failed'}.** The scope is simulated right-side Fixture A "
          "with the known 24/35 mm geometry and a 32 mm lip.", "",
        "## Stage 1 · Evidence and splits", "",
        "The archived v1 diagnosis and original seals verified. The reused smoke evidence showed that −34 "
        "and +32 mm were visible and missed with either guide arrangement. Prepared +4 and +8 mm both seated "
        "with either arrangement, so they are absent from this repair. Their projected tab position can "
        "overlap the lower-in-finger breakaway grasps described in the archived diagnosis.", "",
        "The extra-training, four-hold development, and pre-pickup plans were committed before collection. "
        "Their identifiers and reset jitter were disjoint from prior collections, including the v1 smoke, "
        "the archived pre-pickup evaluation and all prior sealed tests. The inherited Pool B splits were hash-verified.", "",
        "[v2 precommit](../precommit.json) · [Archived diagnosis](../../breakaway-hold-repair-v1/diagnosis/archived_diagnosis.json) "
        "· [Archived smoke](../../breakaway-hold-repair-v1/results/smoke.json)", "",
    ]
    if {"extra_train", "dev_4hold"} <= docs.keys():
        lines += physical(docs["extra_train"], docs["dev_4hold"])
    if "dev-downstream" in docs:
        lines += downstream(docs["dev-downstream"])
    if "adapter-val" in docs:
        lines += adapter(docs["adapter-val"])
    if "prepickup" in docs:
        lines += pickup(docs["prepickup"])
    lines += [
        "## Sensor boundary and scope", "",
        "The scoring models received RGB crops, encoder features and public commands. Terminal RGB was reserved "
        "for blind review and seating supervision. Ground-truth guide and stop settings and derived hold diagnostics "
        "were used for acquisition, pairing or analysis. Forecast choices were sealed before execution. "
        "The lower-level grasp and place execution used the existing sensor-driven skills. Learning those skills "
        "is separate follow-up work.", "",
    ]
    tests = RESULTS / "pytest.log"
    if tests.exists():
        lines += ["## Verification", "", tests.read_text().strip().splitlines()[-1], "",
                  "[Test log](pytest.log) · [v2 checksums](verification.json)", ""]
    with (RESULTS / "REPORT.md").open("x") as stream:
        stream.write("\n".join(lines))
    code = sorted((OUT.parents[1] / "training/breakaway_hold_repair_v2").glob("*.py"))
    artifacts = sorted(p for p in RESULTS.iterdir() if p.suffix in (".md", ".json") or p.name == "pytest.log")
    write(RESULTS / "verification.json", dict(last_stage=stage, gate_passed=passed,
          sources=seal(OUT.parents[1], [str(p.relative_to(OUT.parents[1])) for p in code]),
          results=seal(OUT, [str(p.relative_to(OUT)) for p in artifacts])))


if __name__ == "__main__":
    log("report")
    report()
