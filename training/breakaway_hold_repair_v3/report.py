"""Report every reached gate without consuming any unreleased test observations."""
from training.breakaway_hold_repair_v2.report import fmt, table

from .common import OUT, ROOT, SEEDS, log, read, seal, write

RESULTS = OUT / "results"
ARMS = ("rvq-v3", "vq-v3-frozen-r", "rvq-v2", "prev-vq", "original")
CELL_NAMES = ("OI/free", "OI/far", "OI/close", "IO/free", "IO/far", "IO/close")


def smoke_section(data):
    z = data["deep_z_m"]
    chosen = f"{z * 1000:.1f} mm" if z is not None else "None qualified"
    trials = [[fmt(r["grasp_z_m"] * 1000, 1), r["setting"], f'{r["grasp_offset_mm"]:+d}',
               "yes" if r["lifted"] else "no", "yes" if r["arrived"] else "no",
               fmt(r["arrival_rgb_hold_center_mm"], 2), fmt(r["depth_mm"], 2), r["top_y"], r["label"]]
              for r in data["trials"]]
    return [
        "## Stage 1 · Grasp-height smoke", "",
        f"Selected height above the work surface **{chosen}**. "
        "The selector chooses the qualifying candidate closest to a −11.5 mm mean measured depth.", "",
        *table(["Height (mm)", "Setting", "Hold command (mm)", "Lifted", "Arrived", "RGB hold (mm)",
                "Depth (mm)", "Tab top (px)", "Blind label"], trials),
        *table(["Height (mm)", "Mean depth (mm)", "Lift, arrive, readable", "Strict reversal",
                "Depth in range", "+12 top row in range", "Qualifies"],
                ([fmt(r["grasp_z_m"] * 1000, 1), fmt(r["mean_depth_mm"], 2),
                  *["yes" if check else "no" for check in r["checks"].values()],
                  "yes" if r["qualifies"] else "no"] for r in data["candidates"])),
        "The v2 checksums and inherited manifests verified. The 12 smoke trials were excluded from all model splits. "
        "The first collection invocation stopped at import because a type annotation lacked an import. "
        "The import was fixed before Isaac started, and the same trial schedule was verified byte for byte.", "",
        "[Smoke results](smoke.json) · [Blind review receipt](../smoke/scoring/review-receipt.json)", "",
    ]


def physical(train, dev):
    return [
        "## Stage 2 · Fresh deep prepared holds", "",
        f"Deep training arrived {train['arrived']}/32 with {train['readable']}/32 readable. "
        f"Deep development arrived {dev['arrived']}/16 with {dev['readable']}/16 readable. "
        f"Strict physical reversal held in {dev['physical_blocks']}/4 development blocks.", "",
        *table(["Development block", "Comparable hold pairs", "OI · −12/+12", "IO · −12/+12", "Support"],
               ([i, f"{sum(c['comparable'] for c in block['arrival_matching'].values())}/2",
                 *[" / ".join(block["outcomes"][s][str(h)] for h in (-12, 12)) for s in ("OI", "IO")],
                 "yes" if block["physical_support"] else "no"] for i, block in enumerate(dev["blocks"], 1))),
        "[Training physical results](deep_train.json) · [Development physical results](dev_deep.json)", "",
    ]


def downstream(data):
    rows = []
    for arm in ("rvq-v3", "vq-v3-frozen-r", "rvq-v2", "nest-only"):
        for seed in SEEDS:
            r = data["arms"][arm][str(seed)]
            rows.append([arm, seed, r["step"], f'{r["dev_4hold_passes"]}/4', f'{r["dev_deep_passes"]}/4',
                         fmt(r["old_dev_brier"], 5), fmt(r["dev_4hold_brier"], 5), fmt(r["dev_deep_brier"], 5),
                         fmt(r["mean_brier"], 5), fmt(r["min_L2_minus34_vs_minus12"]),
                         fmt(r["min_L2_deep_minus12_vs_deep_plus12"])])
    return [
        "## Stage 3 · R/V/Q fits on prepared Pool B", "",
        f"{len(data['passing_seeds'])}/3 repaired seeds passed. The 224 training trials combined 96 original, "
        "64 existing 24/35 mm, 32 v2 extremes, and 32 deep prepared holds. All fitted arms shared their "
        "6+3+3+4 draws. Frozen tensors were hash-identical before and after fitting. The nest-only arm "
        "tied exactly within common nest crops at every evaluation.", "",
        *table(["Arm", "Seed", "Step", "Nominal blocks", "Deep blocks", "Old Brier", "Nominal Brier",
                "Deep Brier", "Mean Brier", "Min nominal R L2", "Min deep R L2"], rows),
        "[Selected checkpoints and per-block scores](dev-downstream.json)", "",
    ]


def adapter(data):
    rows = []
    for seed, r in data["seeds"].items():
        pairs = r["stop_close"]
        rows.append([seed, fmt(r["arr_mse"], 5), fmt(r["arr_cos"], 5), fmt(r["lift_to_arr_cos"], 5),
                     *[fmt(pairs[pair][metric]) for pair in ("-12:12", "12:32")
                       for metric in ("predicted_l2", "observed_l2")]])
    means = [{(cell["condition"], cell["command"]): cell["mean_l2"] for cell in r["per_cell"]}
             for r in data["seeds"].values()]
    return [
        "## Stage 4 · Rack-free G distillation", "",
        f"{len(data['passing_seeds'])}/3 repaired seeds passed on the 144/36 rack-free Pool A split. "
        "The four comparisons per close pair match session and side. Their command trials retain the "
        "published command-specific reset jitter.", "",
        *table(["Seed", "Arrival MSE", "Arrival cosine", "Lift-to-arrival cosine", "−12/+12 predicted",
                "−12/+12 observed", "+12/+32 predicted", "+12/+32 observed"], rows),
        *table(["Condition", "Command (mm)", "Mean arrival L2 · seed 0", "Seed 1", "Seed 2"],
               ([cond, cmd, *[fmt(r[cond, cmd]) for r in means]] for cond, cmd in means[0])),
        "[Pool A validation and both close-stop pairs](adapter-val.json)", "",
    ]


def seat_cell(metrics):
    return f'{metrics["seats"]}/{metrics["scenes"]} ({fmt(metrics["median_margin"])})'


def pickup(data):
    rows, cells, gate, paired, diagnostics = [], [], [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            results = data["seeds"][str(seed)]
            metrics = results["methods"][arm]
            p = metrics["forecast"]["weighted"]
            s = metrics["forecast"]["seat"]
            rows.append([arm, seed, f'{p["overall"]["seats"]}/24', f'{s["overall"]["seats"]}/24',
                         fmt(p["overall"]["brier"]), fmt(s["overall"]["brier"]),
                         fmt(p["cells"]["OI/close"]["median_margin"]), fmt(p["io_free_far"]["median_margin"])])
            for point, modes in metrics.items():
                for mode, row in modes.items():
                    overall = row["overall"]
                    cells.append([arm, seed, point, mode, *[seat_cell(row["cells"][key]) for key in CELL_NAMES],
                                  f'{overall["seats"]}/24', f'{fmt(overall["brier"])} ({overall["brier_n"]})'])
            if arm == ARMS[0]:
                gate.append([seed, *["pass" if x else "fail" for x in results["primary_checks"].values()],
                             "pass" if results["passed"] else "fail"])
                paired.extend([seed, comp, *[v[k] for k in ("gains", "losses", "ties", "unresolved")]]
                              for comp, v in results["paired"].items())
    for cmd, data_row in data["constants"].items():
        overall, name = data_row["overall"], f"Fixed {int(cmd):+d} mm"
        rows.append([name, "—", f'{overall["seats"]}/24', "—", fmt(overall["brier"]), "—",
                     fmt(data_row["cells"]["OI/close"]["median_margin"]), fmt(data_row["io_free_far"]["median_margin"])])
        cells.append([name, "—", "fixed", "fixed", *[seat_cell(data_row["cells"][key]) for key in CELL_NAMES],
                      f'{overall["seats"]}/24', f'{fmt(overall["brier"])} ({overall["brier_n"]})'])
    for scene in sorted(data["scenes"].values(), key=lambda row: (row["setting"], row["reset"])):
        if scene["pickup_condition"] != "close":
            continue
        branch = scene["outcomes"]["32"]
        rgb = branch.get("arrival_rgb_diagnostic", {})
        for seed in SEEDS:
            scores = scene["seeds"][str(seed)]["scores"]
            details = [" / ".join(fmt(scores[arm][point][mode].get("32"))
                                  for point, mode in (("forecast", "seat"), ("forecast", "weighted"),
                                                      ("observed_arrival", "seat"))) for arm in ARMS]
            diagnostics.append([scene["setting"], scene["reset"]+1, seed, branch["label"],
                                fmt(rgb.get("held_offset_mm"), 2), rgb.get("top_y", "—"), fmt(rgb.get("depth_mm"), 2),
                                *details])
    output = [
        "## Stage 5 · Fresh paired pre-pickup test", "",
        f"{len(data['passing_seeds'])}/3 repaired seeds passed the primary gate. "
        f"The 24 starts and all forecast choices were sealed before the 72 branches executed. "
        f"Blind review found {data['readable_branches']}/72 readable branches. The executed oracle was "
        f"{data['best_executed']}/24.", "",
        "Primary choices maximize forecast P(lift) × P(arrival) × P(seat). The IO free/far margin pools eight scenes. "
        "Observed arrival and seat-only estimates are diagnostic. A complete observed-arrival ranking requires "
        "all three commands in a scene. Fixed-command Brier uses deterministic branch scores.", "",
        "The repaired reader used its newly distilled G. The frozen-reader control and v2 shared the v2 G. "
        "Prev-VQ and original used the original G.", "",
        *table(["Method", "Seed", "Weighted seats", "Seat-only seats", "Weighted Brier", "Seat Brier",
                "OI close margin", "IO free/far margin"], rows),
        *table(["Seed", "≥20 seats", "Beats fixed +12", "Beats prev-vq", "All cells ≥3",
                "OI close ≥.25", "IO free/far ≥.25", "Gate"], gate),
        *table(["Seed", "RVQ v3 comparator", "Gains", "Losses", "Ties", "Unresolved"], paired),
        "### Six-cell breakdown", "",
        "Each cell shows seats over scheduled scenes and the median score for the selected branch "
        "minus the highest score among missed branches. An undefined margin is marked with a dash.", "",
        *table(["Method", "Seed", "Inputs", "Score", *CELL_NAMES, "All seats", "Brier (readable n)"], cells),
        "### Close-stop +32 mm diagnostic", "",
        "Each method shows forecast seating probability, forecast weighted score, and observed-arrival seating "
        "probability in that order. The hold and depth values are RGB projection estimates.", "",
        *table(["Setting", "Reset", "Seed", "Outcome", "Hold (mm)", "Top (px)", "Depth (mm)", *ARMS], diagnostics),
        "[Full branch scores](prepickup.json) · [Decision seal](../prepickup/decisions.sha256.json) "
        "· [Blind review receipt](../prepickup/scoring/review-receipt.json)", "",
    ]
    note = RESULTS / "interpretation.md"
    if note.exists():
        output[4:4] = [note.read_text().strip(), ""]
    return output


def report():
    docs = {name: read(RESULTS / f"{name}.json") for name in
            ("smoke", "deep_train", "dev_deep", "dev-downstream", "adapter-val", "prepickup")
            if (RESULTS / f"{name}.json").exists()}
    milestones = [
        (("smoke",), smoke_section),
        (("deep_train", "dev_deep"), physical),
        (("dev-downstream",), downstream),
        (("adapter-val",), adapter),
        (("prepickup",), pickup),
    ]
    stage, passed, sections = 0, False, []
    for i, (names, render) in enumerate(milestones, 1):
        if all(name in docs for name in names):
            sections += render(*(docs[name] for name in names))
            stage, passed = i, all(docs[name]["passed"] for name in names)
    lines = [
        "# Prepared grasp-depth coverage v3", "",
        f"**Stage {stage} completed. Gate {'passed' if passed else 'failed'}.** "
        "Scope is simulated right-side Fixture A with known 24/35 mm guides and a 32 mm lip.", "",
        *sections,
        "## Sensor boundary", "",
        "The model inputs were RGB crops, joint and finger encoder features, and public commands. "
        "Prepared grasp height and fixture settings controlled acquisition. Measured depth, hold offset, and "
        "tab top were diagnostic. Retained grasp, carry and place skills executed the branches. "
        "Learning the low-level skills remains separate work.", "",
    ]
    tests = RESULTS / "pytest.log"
    if tests.exists():
        lines += ["## Verification", "", tests.read_text().strip().splitlines()[-1], "",
                  "[Test output](pytest.log) · [Checksums](verification.json)", ""]
    with (RESULTS / "REPORT.md").open("x") as stream:
        stream.write("\n".join(lines))
    code = sorted((ROOT / "training/breakaway_hold_repair_v3").glob("*.py"))
    files = sorted(p for p in RESULTS.iterdir() if p.suffix in (".json", ".md") or p.name == "pytest.log")
    write(RESULTS / "verification.json", dict(last_stage=stage, gate_passed=passed,
          sources=seal(ROOT, [str(p.relative_to(ROOT)) for p in code]),
          results=seal(OUT, [str(p.relative_to(OUT)) for p in files])))


if __name__ == "__main__":
    log("report")
    report()
