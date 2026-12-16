"""C0 carrier readout signatures. All eligibility decisions stay closed."""

from training.revision_v22.contracts import ROOT, check, digest, hashes, load
from training.revision_v226_camera.readout import signed
from training.revision_v226_redesign import protocol as previous, shadow, metrics
from . import registration as reg

SCOPE = reg.REPORT / "readout.json"
write = previous.write


def specification():
    cfg = reg.config()
    previous.bound()
    previous.require_training()
    check(
        load(reg.SIGN)["bundle"] == digest(reg.REG) and load(reg.REG)["bindings"] == reg.bindings(),
        "Changed simulation",
    )
    files = [
        reg.SIGN,
        reg.REG,
        reg.PLAN,
        reg.previous.MANIFEST,
        previous.FIT,
        previous.HANDS,
        previous.BANK,
        previous.PACKETS,
        shadow.SCOPE,
        reg.base.AUTH,
        ROOT / "training/revision_v226_contrast/contrast.py",
        ROOT / "sim/revisewam_v23/carrier.py",
        *[previous.path(d) for d in previous.DIETS],
        *[
            reg.DIR / (s + ".py")
            for s in (
                "__init__",
                "protocol",
                "registration",
                "capture",
                "lineage",
                "forecast",
                "motors",
                "observe",
                "analysis",
                "contrast",
                "external",
                "run",
            )
        ],
        *[
            ROOT / "training" / d / (s + ".py")
            for d, files in (
                ("revision_v226_support", ("before", "sources", "motors", "measure")),
                (
                    "revision_v226_redesign",
                    (
                        "protocol",
                        "inputs",
                        "camera",
                        "port",
                        "codec",
                        "learn",
                        "visual",
                        "worker",
                        "metrics",
                        "response",
                        "shadow",
                    ),
                ),
                ("revision_v21", ("hold_reference", "executor", "instrument", "events")),
                (
                    "revision_v2",
                    ("features", "handoff", "replay", "sensors", "evaluate", "control_data"),
                ),
                (
                    "revision_v22",
                    ("registry", "joint_audit", "clearance_replay", "reviewer", "events"),
                ),
                ("revision_v225", ("sensors",)),
                ("fixture_seat_evaluation", ("terminal",)),
            )
            for s in files
        ],
    ]
    return dict(
        files=hashes(files),
        names=list(metrics.NAMES),
        diets=list(previous.DIETS),
        panel=cfg["panel_mm"],
        conditions=list(cfg["feeds"]),
        tracks=cfg["stations"],
        actors=cfg["bundle"],
        reviewer=reg.base.reviewer.verify_reviewer(),
        release=[digest(v) for v in shadow.payloads()],
        training=False,
        qualification=False,
        eligible=False,
        scorer="O and W. No unqualified visual answer in any decision.",
        matching=cfg["matching"],
        prediction="Balanced diff_Z vs command and empirical mean, all controls kept.",
        opportunities=cfg["contrast"],
        decision=cfg["decision"],
    )


def register():
    check(not reg.LOCK.exists() and not SCOPE.exists(), "Late protocol")
    write(SCOPE, specification(), load(reg.SIGN)["created"], False)
    print("Readout sealed", digest(SCOPE), flush=True)


def bound():
    blob = signed(SCOPE)
    stamp = blob.pop("stamp")
    check(blob == specification() and stamp > load(reg.SIGN)["created"], "Readout drift")
    return stamp
