"""Render the last applicable gate and trial-level evidence for the known fixture."""
from collections import Counter
import sys

from .protocol import ARMS, OUT, PYTHON, SEEDS, digest, read, record_command

ARM_NAMES = {"original":"Original","vq":"V/Q repair","original-only":"Original data only","nest-only":"Nest only"}


def table(stage, physical):
    text=[f"## {stage} outcomes", "",
          f"Scheduled {physical['scheduled_trials']} placements, attempted {physical['attempted_trials']}, "
          f"arrived {physical['arrived_trials']}, and readable {physical['readable_trials']}. "
          "Each cell orders −12 mm before +12 mm.", "",
          "| Reset | OI | IO | Comparable hold pairs | Strict reversal |",
          "|---|---|---|---:|---|"]
    for row in physical["comparison_results"]:
        values = [" / ".join(row["outcomes"][key]) for key in ("OI","IO")]
        matches = sum(v["comparable"] for v in row["arrival_matching"].values())
        text.append(f"| {row['session_id'][:8]} | {values[0]} | {values[1]} | {matches}/2 | "
                    f"{'yes' if row['direction']==['OI','IO'] else 'no'} |")
    return text


def models(development,locked):
    text=["## Observed-hold scores", "",
          "Joint reversals require a strict physical reversal and correct paired model margins for both wrist sources.",
          "", "| Arm | Seed | Selected step | Dev joint / 4 | Locked model / 8 | Locked joint / 8 | "
          "Locked joint / eligible | Locked branch AUROC | Original Pool B Brier before → selected | "
          "Original Pool B AUROC before → selected |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for seed in SEEDS:
            key=str(seed)
            row=development["arms"][arm][key]
            original=development["arms"]["original"][key]["old_development"]
            before=original
            if arm!="original":
                before=read(OUT/"models"/arm/f"seed-{seed}.json")["validation"][0]["old_development"]
            old=row["old_development"]
            score=row["new_development"]["joint_reversals"]
            end=locked["arms"][arm][key] if locked else None
            locked_fields="— | — | — | —"
            if end:
                rate=(f"{end['joint_reversals']}/{end['physical_reversals']}" if end["physical_reversals"] else "—")
                auroc=end["branch_metrics"]["auroc"]
                locked_fields=(f"{end['model_reversals']}/8 | {end['joint_reversals']}/8 | {rate} | "
                               f"{f'{auroc:.3f}' if auroc is not None else '—'}")
            text.append(f"| {ARM_NAMES[arm]} | {seed} | {row['step']} | {score}/4 | {locked_fields} | "
                        f"{before['brier']:.3f} → {old['brier']:.3f} | "
                        f"{before['auroc']:.3f} → {old['auroc']:.3f} |")
    text.extend(("", "The nest-only arm's baseline applies the zero-code intervention before any training. "
                  "It tied exactly under the common-nest reversal metric at every validation checkpoint.", "",
                 "[Development margins and branch scores](development-scores.json)"))
    if locked:
        text.extend(("", "Paired locked joint-reversal gains for the V/Q repair by seed are "
                     f"**{' / '.join(str(locked['paired_gains'][str(i)]['original']) for i in SEEDS)}** versus the "
                     f"unchanged checkpoints and **{' / '.join(str(locked['paired_gains'][str(i)]['original-only']) for i in SEEDS)}** "
                     "versus the original-data-only control.", "",
                     "[Locked margins, metrics, and paired gains](locked-scores.json) · "
                     "[Prediction seal issued before terminal review](../locked-predictions.sha256.json)"))
    else:
        for seed in SEEDS:
            for arm in ("original","vq"):
                diagnostic=development["arms"][arm][str(seed)]["grip_geometry"]
                rows=[r for sources in diagnostic.values() for r in sources.values()]
                if rows:
                    distances=[r["hold_code_l2"] for r in rows]
                    shifts=[abs(r["nest_change_in_margin"]) for r in rows]
                    text.extend(("", f"Seed {seed}, {ARM_NAMES[arm]} had −12/+12 grip-code distances "
                                 f"{min(distances):.4f}–{max(distances):.4f} and changed the fixed-wrist seat margin "
                                 f"by {min(shifts):.4f}–{max(shifts):.4f} when swapping the nest."))
    return text


def pickup_rows(result):
    text=["## Sealed pre-pickup test", "",
          f"Best executed branch seated in {result['best_executed']}/12 scenes. "
          f"{result['no_successful_branch']}/12 had no confirmed successful branch.", "",
          "| Seed | Original seats | Repair seats | Paired gains | Paired losses | "
          "Misses rescued by arrival code | Both codes missed | Repair +32 mm selections (missed) |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    substitutions_unavailable = 0
    for seed,r in result["seeds"].items():
        both_missed = 0
        plus32_missed = 0
        for scene in result["scenes"].values():
            row = scene["seeds"][seed]
            if row["repair_label"] != "missed":
                continue
            plus32_missed += row["sealed_choices"]["vq"] == "32"
            observed = row["rankings"]["weighted"].get("observed_arrival")
            if not observed:
                substitutions_unavailable += 1
            elif scene["branches_scored"][observed[0]]["label"] == "missed":
                both_missed += 1
        text.append(f"| {seed} | {r['original']}/12 | {r['repair']}/12 | {r['gains']} | {r['losses']} | "
                    f"{r['forecast_attributed_losses']} | {both_missed} | {r['selected_plus32']} ({plus32_missed}) |")
    text.extend(("", "The arrival substitution was available in every missed scene."
                 if substitutions_unavailable == 0 else
                 f"The arrival substitution was unavailable for {substitutions_unavailable} missed seed-scene choices "
                 "because a candidate did not yield an arrival.", "Cases where both codes select a miss leave the "
                 "downstream transfer from prepared holds to breakaway arrivals unresolved."))
    text.extend(("", "| Constant command (mm) | Seated | Missed | Unknown |", "|---:|---:|---:|---:|"))
    for command,r in result["constants"].items():
        text.append(f"| {command} | {r['seated']} | {r['missed']} | {r['unknown']} |")
    branches=[r for s in result["scenes"].values() for r in s["branches_scored"].values()]
    arrival=sum(r["arrived"] for r in branches)
    lifted=sum(r["lifted"] for r in branches)
    hist=Counter(r["label"] for r in branches)
    deltas=[r["start_tab_rgb_delta_mm"] for r in branches if "start_tab_rgb_delta_mm" in r]
    text.extend(("", f"Executed {len(branches)} branches. {lifted} lifted, {arrival} arrived, and "
                 f"{len(branches)-hist['unknown']} had readable terminal labels. The +32 mm command was the "
                 f"only confirmed successful branch in {result['plus32_unique_successes']} scenes. "
                 "All policies used the same archived start per scene. The largest observed RGB-estimated "
                 f"tab-centre change on replay was {max(deltas,default=0):.3f} mm.", "",
                 "Forecast attribution compares the same three candidate commands, the same nest code and the "
                 "same sealed lift and arrival weight per command. A loss is attributed to forecasting only "
                 "when the arrival code restores a seated choice over the missed forecast choice. Rankings "
                 "requiring an unavailable observed code are omitted from that diagnostic.", "",
                 "The first panel-staging command resolved the legacy review module from the wrong import path. "
                 "I reran panel staging with the production reviewer using the existing branch receipts and "
                 "choice seals.", "",
                 "[Per-scene commands, seats, and both diagnostic rankings](prepickup.json) · "
                 "[Sealed choices](../prepickup/decisions.sha256.json) · "
                 "[Blind terminal review receipt](../prepickup/scoring/review-receipt.json)"))
    return text


def optional(name):
    path=OUT/"results"/f"{name}.json"
    return read(path) if path.exists() else None


def report():
    dev=optional("development-physical")
    fit=optional("development-scores")
    physical=optional("locked-physical")
    locked=optional("locked-scores")
    pickup=optional("prepickup")
    if pickup:
        last="Sealed pre-pickup evaluation completed."
    elif locked:
        last=("Locked observed-hold evaluation passed." if locked["passed"] else
              "Locked observed-hold evaluation ended with insufficient physical support."
              if not locked["physical_supported"] else "Locked observed-hold model threshold failed.")
    elif fit:
        last=("Development model threshold passed." if fit["passed"] else "Development model threshold failed.")
    elif dev:
        last=("Development physical support passed." if dev["passed"] else
              "Development stopped with insufficient physical support.")
    else:
        last="Split and manifest checks completed."
    lines=["# Known-geometry V/Q repair", "",last]
    if dev:
        lines.extend(("",f"The strict reversal had physical support in {dev['strict_reversal_comparisons']}/4 "
                      "fresh development reset blocks."))
    if locked:
        def counts(arm):
            return " / ".join(f"{locked['arms'][arm][str(i)]['joint_reversals']}/8" for i in SEEDS)
        lines.append(f"On the locked resets, {locked['physical_reversals']}/8 had physical support. "
                     f"V/Q repair joint reversals by seed were {counts('vq')}, versus {counts('original')} "
                     f"for the unchanged checkpoints and {counts('original-only')} for the original-data-only control.")
    if pickup:
        first_pass = lambda arm: " / ".join(f"{pickup['seeds'][str(i)][arm]}/12" for i in SEEDS)
        lines.append(f"Sealed pre-pickup first-pass seats by seed were {first_pass('repair')} for the repair "
                     f"and {first_pass('original')} for the original policies. The best executed command seated "
                     f"in {pickup['best_executed']}/12 scenes.")
    lines.extend(("", "This run tests fresh resets at the same right-side Fixture A geometry in Isaac Sim. "
                 "The lip is fixed at +32 mm. OI (35/24 mm) favors −12 mm and IO (24/35 mm) favors +12 mm. "
                 "The v1 study tested new guide magnitudes and stopped at 25/34 mm. The present result is "
                 "limited to the confirmed 24/35 mm geometry.", "",
                 "The optimizer split contains 96 published Pool B trials and the 64 existing 24/35 mm "
                 "practice trials. The 48 published Pool B development trials measure retention. "
                 "The new development and locked reset assignments were precommitted and disjoint from the "
                 "prior jobs. Fixture geometry is a setup command. The model receives RGB and finger "
                 "encoder history. Scripted motor control uses the public grasp command, RGB and joint encoders. "
                 "Terminal RGB was reviewed blind to conditions and commands.", "",
                 "[Split IDs and example hashes](../splits.json) · [Precommit and thresholds](../precommit.json) · "
                 "[Commands](commands.log)"))
    if dev:
        lines+=[""]+table("Fresh development",dev)
        lines.extend(("", "[Development physical labels and matching](development-physical.json) · "
                      "[Blind arrival receipt](../development/audit/arrival-review-receipt.json) · "
                      "[Blind terminal receipt](../development/scoring/review-receipt.json)"))
    if physical:
        lines+=[""]+table("Locked resets",physical)
        lines.extend(("", "[Locked physical labels and matching](locked-physical.json) · "
                      "[Blind arrival receipt](../locked/audit/arrival-review-receipt.json) · "
                      "[Blind terminal receipt](../locked/scoring/review-receipt.json)"))
    if fit:
        lines+=[""]+models(fit,locked)
        lines.extend(("", "Only V/Q updated. Tensor hashes for E, both F transitions (and the rest of the base model), "
                      "R, and G matched before and after each warm start.", "",
                      "[Selection and weight hashes](../models/selection.json)"))
    if pickup:
        lines+=[""]+pickup_rows(pickup)
    elif not locked:
        lines.extend(("", "Pre-pickup testing is gated on a passed locked observed-hold evaluation."))
    (OUT/"results/REPORT.md").write_text("\n".join(lines)+"\n")
    print(last)


if __name__ == "__main__":
    record_command(OUT,[PYTHON,"-m","training.known_geometry_vq.report",*sys.argv[1:]])
    report()
