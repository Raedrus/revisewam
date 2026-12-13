"""Restore the trusted private v1.30 companion into a fresh, matching Linux checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = "ReviseWAM-data-v1.30.tar.zst"
DINO = "ReviseWAM-dino-v1.30.tar.zst"
STAMP = "report-times.json"


def require(ok, detail):
    if not ok:
        raise SystemExit(detail)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, folder):
    subprocess.run(["tar", "--zstd", "--no-same-owner", "--no-same-permissions",
                    "-xf", str(archive), "-C", str(folder)], check=True)


def install_cache(tarfile):
    hub = Path.home() / ".cache/torch/hub"
    with tempfile.TemporaryDirectory(prefix="revisewam-dino-") as tmp:
        unpacked = Path(tmp)
        extract(tarfile, unpacked)
        paths = []
        for p in unpacked.rglob("*"):
            require(not p.is_symlink(), f"Unexpected cache symlink {p}")
            if not p.is_file():
                continue
            dst = hub / p.relative_to(unpacked)
            if dst.exists():
                require(dst.is_file() and digest(p) == digest(dst),
                        f"Existing cache differs at {dst}. Use a clean HOME for this replay.")
            else:
                paths.append((p, dst))
        for src, dst in paths:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as inp, dst.open("xb") as out:
                shutil.copyfileobj(inp, out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("companion", type=Path, help="Trusted directory provided by the project owner")
    args = cli.parse_args()
    folder = args.companion.resolve()
    require(folder != ROOT and ROOT not in folder.parents, "Store the companion outside the checkout.")
    require(git("rev-parse", "--show-toplevel") == str(ROOT), "Not a project checkout")
    require(git("status", "--porcelain", "--ignored", "--untracked-files=normal") == "",
            "Use a fresh checkout. Existing work and ignored outputs will not be overwritten.")
    checks = {k: v for v, k in (line.split("  ", 1)
              for line in (folder / "SHA256SUMS").read_text().splitlines())}
    for name in ("REVISION", STAMP, DINO, DATA):
        require(digest(folder / name) == checks[name], f"Checksum mismatch for {name}")
    require((folder / "REVISION").read_text().strip() == git("rev-parse", "HEAD"),
            "Checkout revision differs from the companion.")
    stamps = json.loads((folder / STAMP).read_text())
    allowed = set(git("ls-files", "reports").splitlines())
    for rel, record in stamps.items():
        p = ROOT / rel
        require(rel in allowed and p.is_file() and not p.is_symlink() and
                digest(p) == record["sha256"], f"Report mismatch: {rel}")
    print("Companion and checkout verified. Installing pinned DINOv2 files.", flush=True)
    install_cache(folder / DINO)
    print("Restoring research data with original timestamps.", flush=True)
    extract(folder / DATA, ROOT)
    for rel, record in stamps.items():
        p = ROOT / rel
        os.utime(p, ns=(p.stat().st_atime_ns, record["mtime_ns"]))
        require(p.stat().st_mtime_ns == record["mtime_ns"], "Use nanosecond file timestamps.")
    require(not git("status", "--porcelain", "--untracked-files=no"),
            "Restoration changed tracked files. Review git status before use.")
    for path in ("SHA256SUMS", "parent-v1.29.sha256"):
        subprocess.run(["sha256sum", "--quiet", "-c", "reports/revision-selective-20261213/" + path],
                       cwd=ROOT, check=True)
    print("Restored both experiment ledgers. See handoff/V1_30.md for model replay.")


if __name__ == "__main__":
    main()
