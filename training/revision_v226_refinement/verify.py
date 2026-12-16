"""Reconstruct the registered experiment and verify deterministic records without writes."""

from training.revision_v22.contracts import check, serial
from . import study, menus, scoring, grips, envelope, bundle, replay, factors


def verify(full=False):
    study.validate()
    if full:
        study.run(again=True)
        menus.run(again=True)
    for module, path in (
        (scoring, scoring.RESULT),
        (grips, grips.FILE),
        (envelope, envelope.RESULT),
        (factors, factors.FILE),
    ):
        check(serial(module.audit()) == path.read_bytes(), "Recomputation changed " + path.name)
        print("Reproduced", path.name, flush=True)
    if full:
        bundle.run(again=True)
        replay.run(again=True)


if __name__ == "__main__":
    verify(full=True)
