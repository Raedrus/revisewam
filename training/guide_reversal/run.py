"""Supervise manifest sessions and capture exact commands and separate logs."""
import argparse
import os
import subprocess

from .protocol import OUT, PYTHON, ROOT, load_stage, record_command, stage_root


def collect(stage):
    folder = stage_root(stage)
    _, sessions = load_stage(folder, sources=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    for session in sessions:
        ident = session["session_id"]
        command = [PYTHON, "-u", "-m", "training.guide_reversal.collector", str(folder), ident]
        record_command(OUT, ["env", f"PYTHONPATH={ROOT}", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                             "PYTHONDONTWRITEBYTECODE=1", *command])
        with (folder / "logs" / f"{ident}.log").open("a") as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "qualification", "confirmation", "train", "development", "locked"))
    collect(parser.parse_args().stage)
