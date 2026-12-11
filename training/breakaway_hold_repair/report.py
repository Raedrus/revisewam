"""Report the last completed gate and the evidence that determined it."""
from .common import OUT, log, read


def optional(name):
    path=OUT/"results"/f"{name}.json"
    return read(path) if path.exists() else None


def render():
    diagnosis=read(OUT/"diagnosis/archived_diagnosis.json")
    smoke=optional("smoke")
    if smoke:
        last=f"Stage 1 prepared-hold smoke check {'passed' if smoke['passed'] else 'failed'}."
    else:
        last=f"Stage 0 archived diagnosis {'passed' if diagnosis['verification']['passed'] else 'failed'}."
    lines=["# Breakaway hold-coverage repair", "",last]
    if smoke and not smoke["passed"] and not smoke["checks"]["mid_pattern_available"]:
        lines.append("Both intermediate candidates, +4 mm and +8 mm, seated in both guide settings. "
                     "An eligible intermediate hold had to miss at OI and seat at IO.")
    lines.extend((
           "This run concerns the right-side 24/35 mm guide settings on known Fixture A in Isaac Sim.",
           "", "## Archived diagnosis", "",
           "Replayed all 36 prior branches. For seeds 0 and 1, the four misses when ranking by observed-hold seating "
           "probability were all +32 mm choices at IO with free or far pickup. The prepared +32 mm centroid "
           "still scored above 0.98 at IO for both seeds. For OI close, the two commands moved the visible tab "
           "edge by 59–61 pixels while the corresponding observed codes were 0.047–0.143 apart across seeds "
           "and resets. Pool A recorded 180/180 lifts and 180/180 arrivals.",
           "", "The archive replay used the same single-branch inference shape as the sealed policy. "
           "The initial batched CPU replay differed slightly from the sealed probabilities.",
           "", "[Archived diagnosis and per-branch scores](../diagnosis/DIAGNOSIS.md)"))
    if smoke:
        lines.extend(("", "## Prepared smoke trials","",
                      f"{sum(r['lifted'] for r in smoke['trials'])}/8 lifted, "
                      f"{sum(r['arrived'] for r in smoke['trials'])}/8 arrived, and "
                      f"{sum(r['readable'] for r in smoke['trials'])}/8 were readable.",
                      "", "| Prepared hold (mm) | Setting | Lifted | Arrived | Wrist tab top row (px) | Terminal label |",
                      "|---:|---|---|---|---:|---|"))
        for row in sorted(smoke["trials"],key=lambda row:(row["grasp_offset_mm"],row["setting"])):
            lines.append(f"| {row['grasp_offset_mm']:+} | {row['setting']} | "
                         f"{'yes' if row['lifted'] else 'no'} | {'yes' if row['arrived'] else 'no'} | "
                         f"{row['top_y'] if row['top_y'] is not None else '—'} | {row['label']} |")
        absent=[name for name,passed in smoke["checks"].items() if not passed]
        actual=smoke["mid_hold_mm"]
        if absent:
            failure_text={
                "all_lifted":"at least one trial failed to lift",
                "all_arrived":"at least one trial failed to arrive",
                "all_readable":"at least one terminal outcome was unreadable",
                "hold_-34_both_missed":"−34 mm did not miss in both settings",
                "hold_32_both_missed":"+32 mm did not miss in both settings",
                "hold_-34_visible_top_y":"−34 mm top row did not reach 440 px in both settings",
                "hold_32_visible_top_y":"+32 mm top row was not at or above the 340 px image row in both settings",
                "mid_pattern_available":"neither +4 nor +8 mm qualified as the intermediate hold",
            }
            lines.extend(("", "The run stopped at the prespecified smoke gate.",
                          "", *[f"- {failure_text[name]}." for name in absent],
                          "", "The intermediate hold stayed unset. Expanded collection, fitting, adapter distillation "
                          "and fresh pre-pickup evaluation were gated off."))
        else:
            lines.extend(("", f"Selected {actual:+} mm as the intermediate hold."))
        lines.extend(("", "[Smoke results](smoke.json) · "
                      "[Blind terminal review receipt](../smoke/scoring/review-receipt.json) · "
                      "[Smoke manifest seal](../smoke/manifest.sha256.json)"))
    lines.extend(("", "The diagnosis used recorded RGB, encoder data and public commands. "
                  "Numeric hold estimates and tab-edge measurements were used for diagnosis only.", "",
                  "[Commands](commands.log)"))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    log("report")
    (OUT/"results/REPORT.md").write_text(render())
