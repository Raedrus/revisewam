"""Complete visual record for the 28 matched groups, with both repeats retained."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v22.contracts import check, load, digest, publish
from training.revision_v226_camera.readout import signed
from training.revision_v226_support.video import label
from . import registration as reg, observe, external, contrast

VIDEO = reg.REPORT / "paired-replay.mp4"
TIMELINE = reg.REPORT / "replay-index.json"
FPS = 30
DIV = 3


def packet(i, row, obs, score):
    folder = reg.STORE / row["slot"]
    check(obs["slot"] == row["slot"] == score["slot"], "Different visual evidence")
    if obs["status"] == "interrupted":
        return dict(
            index=i,
            ticks=0,
            stop=0,
            lift=0,
            arrival=0,
            missing=True,
            result="INTERRUPTED",
            phase="UNKNOWN",
        )
    check(obs["source"] == digest(folder / "seal.json"), "Motion drift")
    seal = load(folder / "seal.json")
    for n in ("images.npz", "motion.npz", "outcome.json"):
        check(seal[n] == digest(folder / n), "Different frame stream")
    m = unpack(folder / "motion.npz")
    record = load(folder / "outcome.json")
    pixels = unpack(folder / "images.npz")["crops"]
    check(
        len(m["frames"]) == len(pixels)
        and pixels.shape[1:] == (4, 128, 128, 3)
        and m["frames"][0] == 0
        and record["ticks"] == len(m["targets"]),
        "Bad frames",
    )
    t = record["ticks"]
    end = t - 45 if obs["status"] == "withdrawn" else t
    status = "SEATED" if score["success"] else "MISS" if score["scored"] else "STOPPED"
    signal = {True: "Clear", False: "No clear", None: "Unresolved"}[obs["clear"]]
    return dict(
        index=i,
        ticks=t,
        stop=end,
        lift=record["boundaries"].get("lift", end),
        arrival=record["boundaries"].get("arrival", end),
        missing=False,
        pixels=pixels,
        frames=m["frames"],
        result=status,
        phase=signal,
    )


def image(c, t):
    if c["missing"]:
        return np.zeros((128, 256, 3), np.uint8)
    i = int(c["frames"].searchsorted(min(t, c["ticks"]), side="right")) - 1
    k = 0 if t < c["lift"] else 3
    return np.concatenate([c["pixels"][i, k], c["pixels"][i, 1]], axis=1)


def filters(p, l, goal, clips):
    x, z = goal
    lines = [
        label(
            f"REVISEWAM   /   I-10      ·      SETUP {p+1}     /     RACK {l}      ·      3x SIMULATION TIME",
            36,
            24,
            16,
            "12645B",
            True,
        ),
        label(
            f"Assigned grasp     {x:+d} mm offset     /     {z} mm height", 36, 53, 31, bold=True
        ),
        label("Free pickup", 36, 116, 23, "183C50", True),
        label("Two 2 mm supports", 662, 116, 23, "183C50", True),
        label(
            "Each pair shows the task crop and wrist camera. The task crop switches from pickup to rack after lift.",
            36,
            820,
            18,
            "38505F",
        ),
        label(
            "Final labels show the sensor event and the independent score. Stopped attempts earned no seat credit.",
            36,
            853,
            18,
            "38505F",
        ),
    ]
    drawers = []
    for i, c in enumerate(clips):
        y = 158 + (i // 2) * 317
        left = 36 + 626 * (i % 2)
        number = c["index"] + 1
        lines.append(label(f"Take {1+i//2}    /    #{number}", left, y, 18, "435964", True))
        for start, finish, txt in [
            (0, c["lift"], "GRASP"),
            (c["lift"], c["arrival"], "CARRY"),
            (c["arrival"], c["stop"], "PLACE"),
            (c["stop"], c["ticks"], "SETTLING"),
        ]:
            if finish > start:
                lines.append(
                    label(
                        txt,
                        left + 235,
                        y,
                        18,
                        "087268",
                        True,
                        f"gte(n*{DIV},{start})*lt(n*{DIV},{finish})",
                    )
                )
        lines.append(
            label(
                c["phase"] + "   /   " + c["result"],
                left + 213,
                y,
                18,
                "087268" if c["result"] == "SEATED" else "A64121",
                True,
                f"gte(n*{DIV},{c['ticks']})",
            )
        )
    # 256 x 128 input tiles scale to 540 x 270. The same tick drives all four players.
    return (
        "[0:v]split=4[a][b][c][d];"
        + ";".join(
            f"[{name}]crop=256:128:{(i%2)*256}:{(i//2)*128},scale=540:270:flags=bicubic[x{i}]"
            for i, name in enumerate("abcd")
        )
        + ";[x0][x1][x2][x3]xstack=inputs=4:layout=0_0|626_0|0_317|626_317:fill=0xf4f7f6,"
        + "pad=1240:900:36:190:color=0xf4f7f6,"
        + ",".join(lines)
        + ",format=yuv420p[out]"
    )


def render(file, p, l, goal, clips):
    end = (max(c["ticks"] for c in clips) + DIV - 1) // DIV
    n = end + 54
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            "512x256",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            filters(p, l, goal, clips),
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-g",
            "30",
            "-an",
            str(file),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for k in range(n):
            images = [image(c, k * DIV) for c in clips]
            tile = np.vstack((np.hstack(images[:2]), np.hstack(images[2:])))
            proc.stdin.write(tile.tobytes())
    finally:
        proc.stdin.close()
        check(proc.wait() == 0, "Could not render stored footage")
    return n


def run():
    rows = load(reg.REG)["rows"]
    obs = signed(observe.FILE)["records"]
    grades = signed(external.FILE)["records"]
    lookup = {contrast.cellkey(r): i for i, r in enumerate(rows)}
    segments = []
    start = 0
    with TemporaryDirectory() as td:
        d = Path(td)
        for p, l, goal in product((0, 1), ("IO", "OI"), reg.config()["panel_mm"]):
            ids = [lookup[p, l, f, tuple(goal), rep] for rep in range(2) for f in ("free", "flat2")]
            part = d / f"{len(segments):02}.mp4"
            n = render(part, p, l, goal, [packet(i, rows[i], obs[i], grades[i]) for i in ids])
            segments.append(dict(parent=p, rack=l, goal=goal, indices=ids, start=start, frames=n))
            start += n
            print("Rendered group", len(segments), flush=True)
        check(
            sorted(i for s in segments for i in s["indices"]) == list(range(112)), "Missing attempt"
        )
        (d / "segments").write_text("".join(f"file '{p}'\n" for p in sorted(d.glob("*.mp4"))))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(d / "segments"),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-n",
                str(d / "movie.mp4"),
            ],
            check=True,
        )
        count = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "default=nw=1:nk=1",
                str(d / "movie.mp4"),
            ]
        )
        check(int(count) == start, "Missing video frames")
        publish(VIDEO, (d / "movie.mp4").read_bytes())
    publish(
        TIMELINE,
        dict(
            sha=digest(VIDEO),
            observations=digest(observe.FILE),
            grades=digest(external.FILE),
            segments=segments,
            fps=FPS,
            speed=DIV,
            total_frames=start,
            physical_dispatch=False,
            note="Recorded, assigned simulation commands. Left image switches between two logged work crops. Final images held at end.",
        ),
    )


if __name__ == "__main__":
    run()
