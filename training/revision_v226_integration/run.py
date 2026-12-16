"""I-01 deterministic offline jobs. Each invocation writes into a fresh directory."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from training.revision_v22.contracts import ROOT, digest, serial, publish, load, check
from .scope import plan, REPORT

CASES = ("station", "diagnosis", "learning", "revision", "reset", "stream")


def one(out, name):
    cfg = plan()
    check(
        name in CASES and not (out / (name + ".json")).exists(),
        "Unregistered or already recorded job",
    )
    if name == "station":
        from .station_replay import audit

        r = audit()
    elif name == "diagnosis":
        from .diagnosis import audit

        r = audit()
    elif name == "learning":
        from .learning import audit

        r = audit()
    elif name == "revision":
        from .revision import audit

        r = audit()
    elif name == "reset":
        from .reset_probe import audit

        r = audit(out / "journals")
        heads = [
            digest((out / "journals" / f"{i:02d}.jsonl").read_bytes().splitlines()[-1])
            for i in range(cfg["historical"]["route_fit"])
        ]
        publish(out / "heads.json", heads)
    else:
        from .stream_probe import audit

        r = audit(out / "journals", load(out / "reset.json"))
    publish(out / (name + ".json"), r)
    print(name, digest(serial(r)), flush=True)


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONHASHSEED="22601",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for name in CASES:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "training.revision_v226_integration.run",
                "--out",
                str(out),
                "--one",
                name,
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )


def reproduce(reference=REPORT):
    from handoff.check_v226_integration import inspect

    with TemporaryDirectory(prefix="i01-check-") as base:
        new = Path(base) / "replay"
        run(new)
        inspect(new)
        for name in CASES:
            f = name + ".json"
            check((new / f).read_bytes() == (reference / f).read_bytes(), "Changed replay " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--one", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        one(args.out, args.one)
    else:
        run(args.out)
