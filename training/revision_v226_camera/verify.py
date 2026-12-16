"""Local evidence verification. Re-run locked computations without any physical collection."""

from collections import Counter
from training.revision_v22.contracts import check, load, serial, digest
from training.revision_v226 import provenance as prov, role_budget as budget
from training.revision_v226_release import study, score, shortcuts
from . import protocol as p, sources, readout, metrics, cross, reach, dependence

NEXT = p.REPORT / "lineage.json"


def lineage():
    rows, b = sources.authorized(full=False)
    groups = list(prov.assignments().values())
    early = budget._points(groups[:11])
    later = budget._points(groups[11:] + [rows])
    check(len(later) == 89, "Missing future exclusion")
    return dict(
        predecessor=b.previous,
        head=b.head,
        allocation=digest(p.SIGN),
        source=digest(p.LOCK),
        role="intervention_test",
        use="screen",
        slots=len(rows),
        retired=len(b.parents),
        review_pairs=len(load(p.LOCK)["pairs"]),
        geometric=budget.geometric_bound(early, later),
        cycle=p.NAME,
        assignments=digest(p.REG),
    )


def verify_local(full=False):
    from handoff.check_v226_integration import validate

    validate()

    def expect(path, value):
        check(path.read_bytes() == serial(value), "Changed output " + path.name)
        print("Verified", path.parent.name, path.name, flush=True)

    expect(NEXT, lineage())
    expect(metrics.STATS, metrics.audit(replay=full))
    expect(reach.STATS, reach.audit())
    old, _, grid = cross.recover(replay=full)
    expect(dependence.STATS, dependence.analysis(old, grid))
    if full:
        study.run(replay=True)
    expect(score.SCORES, score.audit())
    expect(shortcuts.OUT, shortcuts.audit())
    return dict(
        exposures=72,
        parents=6,
        measured_hands=len(old),
        crossed_values=int(grid.size),
        fit_groups=4,
        deployed_changes=0,
        seat_authority=False,
        complete_replay=full,
    )


if __name__ == "__main__":
    print(verify_local(full=True))
