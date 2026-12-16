"""Paired simulation records. Read sensor crops on their recorded tick schedule without interpolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v22.contracts import check, digest, load, publish
from training.revision_v226_camera.readout import signed
from . import before, measure, registration as reg, sources

VIDEO = reg.REPORT / "paired-grasps.mp4"
KEY = reg.REPORT / "video.json"


def label(text, x, y, size, color="183037", bold=False, when=None):
    face = "DejaVuSans-Bold" if bold else "DejaVuSans"
    attr = f":enable='{when}'" if when else ""
    return f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/{face}.ttf:text='{text}':fontsize={size}:fontcolor=0x{color}:x={x}:y={y}{attr}"


def graph(index, goal, clips):
    x, z = goal
    headers = [
        label("REVISEWAM   /   ORIGINAL RACK IO   /   SENSOR REPLAY", 40, 29, 16, "136960", True),
        label(
            f"Grasp {index+1} of 7     ·     Offset {x:+d} mm     ·     Height {z} mm",
            40,
            67,
            32,
            bold=True,
        ),
        label(
            "Same setup and assigned grasp. Each side uses fresh camera observations.",
            40,
            118,
            19,
            "476169",
        ),
        label("Free pickup", 40, 180, 26, "183037", True),
        label("Two 2 mm supports", 664, 180, 26, "183037", True),
        label(
            "Learned GRASP and CARRY    /    Each recording stops before placement.",
            40,
            629,
            19,
            "183037",
            True,
        ),
        label(
            "Simulation time   ·   First setup and first repeat   ·   A held frame marks the end of a recording.",
            40,
            666,
            16,
            "476169",
        ),
    ]
    for i, clip in enumerate(clips):
        origin = 40 + i * 624
        headers.extend(
            [
                label("Wrist camera", origin, 555, 17, "476169"),
                label("Hand detail", origin + 288, 555, 17, "476169"),
            ]
        )
        if clip is None:
            headers.append(label("Interrupted", origin, 221, 18, "a03a15", True))
        else:
            end = clip["ticks"]
            lift = clip["lift"] if clip["lift"] is not None else end
            for s, rule in (
                ("GRASP", f"lt(n,{lift})"),
                ("CARRY", f"between(n,{lift},{end-1})"),
                ("RECORD ENDS", f"gte(n,{end})"),
            ):
                headers.append(label(s, origin, 221, 17, "136960", True, rule))
    # The four streams are exact stored crops. Scaling and labels are for playback only.
    return (
        "[0:v]split=4[a][b][c][d];"
        + ";".join(
            f"[{name}]crop=128:128:{i*128}:0,scale=280:280:flags=bicubic[x{i}]"
            for i, name in enumerate("abcd")
        )
        + ";[x0][x1][x2][x3]xstack=inputs=4:layout=0_0|288_0|624_0|912_0:fill=0xf2f6f5,"
        "pad=1280:720:40:257:color=0xf2f6f5," + ",".join(headers) + ",format=yuv420p[out]"
    )


def packet(row, obs):
    if obs["status"] == "interrupted":
        return None
    d = reg.STORE / row["slot"]
    check(digest(d / "seal.json") == obs["seal"], "Wrong source")
    m = unpack(d / "motion.npz")
    t = load(d / "outcome.json")
    pixels = unpack(d / "images.npz")["crops"]
    check(
        len(pixels) == len(m["frames"])
        and m["frames"][0] == 0
        and pixels.shape[1:] == (4, 128, 128, 3),
        "Wrong sensor stream",
    )
    return dict(
        pixels=pixels, frames=m["frames"], ticks=t["ticks"], lift=t["boundaries"].get("lift")
    )


def frames(clip, t):
    if clip is None:
        return np.zeros((128, 256, 3), np.uint8)
    j = int(clip["frames"].searchsorted(min(t, clip["ticks"]), side="right")) - 1
    return np.concatenate(clip["pixels"][j, 1:3], axis=1)


def render(out, index, goal, clips):
    n = max((c["ticks"] for c in clips if c), default=0) + 30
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
            "512x128",
            "-framerate",
            "30",
            "-i",
            "pipe:0",
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            graph(index, goal, clips),
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-an",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for t in range(n):
            proc.stdin.write(np.concatenate([frames(c, t) for c in clips], axis=1).tobytes())
    finally:
        proc.stdin.close()
        check(proc.wait() == 0, "Video encoding failed")
    return n


def run():
    rows, _, _ = measure.open_panel()
    observed = measure.read(rows)
    mapping = {
        (tuple(r["goal"]), r["mode"]): (r, o)
        for r, o in zip(rows, observed, strict=True)
        if r["ordinal"] == 0 and r["layout"] == "IO" and r["repeat"] == 0
    }
    check(len(mapping) == 14, "Incomplete recorded panel")
    timeline = []
    with TemporaryDirectory() as d:
        p = Path(d)
        parts = []
        for i, goal in enumerate(before.old.GOALS):
            pair = [mapping[tuple(goal), f] for f in ("free", "flat2")]
            clip = p / f"{i}.mp4"
            n = render(clip, i, goal, [packet(r, o) for r, o in pair])
            parts.append(f"file '{clip}'")
            timeline.append(dict(goal=goal, slots=[r["slot"] for r, o in pair], frames=n))
        (p / "entries").write_text("\n".join(parts) + "\n")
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
                str(p / "entries"),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-n",
                str(p / "all.mp4"),
            ],
            check=True,
        )
        publish(VIDEO, (p / "all.mp4").read_bytes())
    publish(
        KEY,
        dict(
            source=digest(measure.OBS),
            sha=digest(VIDEO),
            fps=30,
            clips=timeline,
            channels=["wrist", "hand"],
            trials=14,
            setup=0,
            layout="IO",
            repeat=0,
            placement=False,
        ),
    )
    print("Rendered", VIDEO, sum(v["frames"] for v in timeline), flush=True)


if __name__ == "__main__":
    run()
