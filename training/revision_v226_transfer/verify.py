"""Local replay of signed I-06 evidence and the arithmetic correction."""

import argparse
from training.revision_v22.contracts import check, serial
from . import (
    protocol,
    reissue,
    bridge,
    before,
    after,
    controls,
    events,
    score,
    stable,
    distortion,
    assemble,
    dispatch,
    factual,
)


def outputs():
    for module in (score, stable, distortion):
        check(module.FILE.read_bytes() == serial(module.audit()), "Mismatch in " + module.FILE.name)
        print("Reproduced", module.FILE.name, flush=True)


def validate(full=False):
    from handoff.check_v226_camera import validate as previous

    previous()
    protocol.registered(deep=True)
    if full:
        protocol.run(True)
        reissue.run(True)
        bridge.run(True)
        before.run(True)
        after.run(True)
        controls.run(True)
    outputs()
    if full:
        assemble.run(True)
        dispatch.run(True)
        factual.run(True)
    print("I-06 verified", dict(full=full, simulation=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    validate(parser.parse_args().full)
