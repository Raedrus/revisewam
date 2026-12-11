"""Run the fresh stages in order after successful archived reproduction."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
import subprocess
import traceback

from .common import ENV, OUT, PYTHON, ROOT, verify_start
from .protocol import verify_precommit
from .report import write_report


def launch(module, *args, log):
    path = OUT / "logs" / log
    with path.open("xb") as stream:
        process = subprocess.run([PYTHON, "-u", "-m", f"training.fixture_b_zeroshot.{module}", *args],
                                 cwd=ROOT, env=os.environ | ENV, stdout=stream, stderr=subprocess.STDOUT)
    return process.returncode, path


def require(result):
    status, log = result
    if status:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-28:])
        raise RuntimeError(f"{log.relative_to(OUT)} exited {status}.\n\n```text\n{tail}\n```")


def workers(phase, manifest):
    indexes = iter(range(len(manifest["scenes"])))
    # Qualify the first worker on its precommitted scene before filling both slots.
    require(launch("scene_runner", phase, str(next(indexes)), log=f"{phase}-00.log"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        def schedule(index):
            return pool.submit(launch, "scene_runner", phase, str(index), log=f"{phase}-{index:02d}.log")

        pending = {schedule(next(indexes)), schedule(next(indexes))}
        completed = 1
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                require(future.result())
            completed += len(finished)
            print(f"{phase} {completed}/{len(manifest['scenes'])} scenes", flush=True)
            for _ in finished:
                index = next(indexes, None)
                if index is not None:
                    pending.add(schedule(index))


def main():
    (OUT / "logs").mkdir()
    stage = "Stage 1A · Precommit"
    try:
        require(launch("protocol", log="precommit.log"))
        manifest = verify_precommit()
        stage = "Stage 1B · Capture"
        workers("capture", manifest)
        for job in manifest["scenes"]:
            verify_start(job["scene_id"])
        stage = "Stage 2 · Decisions"
        require(launch("decide", log="decide.log"))
        stage = "Stage 3 · Execute and score terminal poses"
        workers("execute", manifest)
        stage = "Stage 4 · Join results and route"
        result = launch("score", log="score.log")
        if result[0] in (2, 3) and (OUT / "results/REPORT.md").exists():
            return result[0]
        require(result)
        stage = "Stage 5 · pytest"
        path = OUT / "results/pytest.log"
        with path.open("xb") as stream:
            rc = subprocess.run([PYTHON, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                                 "training/fixture_b_zeroshot/test_protocol.py"], cwd=ROOT,
                                env=os.environ | ENV, stdout=stream, stderr=subprocess.STDOUT).returncode
        from .common import read
        results = read(OUT / "results/fixture_b.json")
        if rc:
            write_report("tests", results=results, failure=f"pytest exited with status {rc}.")
        else:
            write_report("passed", results=results)
        return rc
    except Exception as error:
        traceback.print_exc()
        if not (OUT / "results/REPORT.md").exists():
            write_report("error", failure=f"**{stage}**\n\n{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
