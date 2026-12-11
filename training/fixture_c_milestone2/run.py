"""Execute only the confirmation split in precommitted order."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
import subprocess
import traceback

from .decision import decide
from .protocol import ENV, OUT, PYTHON, ROOT, confirmation, precommit, verify_precommit
from .score import score, write_report


def acquire(phase, index):
    log = OUT / "logs" / f"{phase}-{index:02d}.log"
    with log.open("xb") as stream:
        rc = subprocess.run([PYTHON, "-u", "-m", "training.fixture_c_milestone2.scene_runner", phase, str(index)],
                            cwd=ROOT, env=os.environ | ENV, stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-28:])
        raise RuntimeError(f"{log.name} exited {rc}.\n\n```text\n{tail}\n```")


def stage(phase, count):
    acquire(phase, 0)
    indexes = iter(range(1, count))
    complete = 1
    print(f"{phase}: {complete}/{count}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(acquire, phase, next(indexes)) for _ in range(2)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for task in finished:
                task.result()
            complete += len(finished)
            print(f"{phase}: {complete}/{count}", flush=True)
            for _ in finished:
                index = next(indexes, None)
                if index is not None:
                    pending.add(pool.submit(acquire, phase, index))


def main():
    step = "Precommit"
    try:
        precommit()
        n = len(confirmation(verify_precommit()))
        step = "Common-start capture"
        stage("capture", n)
        step = "Pre-pickup decision issuance"
        decide()
        step = "Execution and terminal PhysX scoring"
        stage("execute", n)
        step = "Receipt verification and repeatability scoring"
        result = score()
        write_report(result)
        return 0
    except Exception as error:
        traceback.print_exc()
        write_report(None, failure=f"**{step}**\n\n{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
