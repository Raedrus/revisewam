"""Compose the synchronized camera recordings with archived forecast overlays."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from training.breakaway_hold_repair_v3.common import OUT, read, verify
from training.breakaway_hold_repair_v3.pickup_policy import DEST

HERE = Path(__file__).resolve().parent.parent
SIZE = (1600, 900)
FPS = 15
LEAD, HOLD = 30, 22
BG = "#0e191a"
PANEL = "#172626"
LINE = "#324745"
INK = "#f5f1e6"
MUTED = "#a6bab2"
ACTIVE = "#bce884"
AMBER = "#ffc37d"
SECTIONS = ("Grasp + lift", "Carry", "Place + settle")
SLOTS = {"OI": "outer / inner", "IO": "inner / outer"}
CHAPTERS = ("oi-+12", "oi-+32", "io-+32")
FONT_DIR = Path("/usr/share/fonts/truetype")
COMMANDS = ("-12", "12", "32")


@lru_cache
def font(size, family="sans"):
    names = {"sans": "dejavu/DejaVuSans.ttf", "bold": "dejavu/DejaVuSans-Bold.ttf",
             "mono": "dejavu/DejaVuSansMono.ttf", "serif": "noto/NotoSerif-Regular.ttf"}
    return ImageFont.truetype(str(FONT_DIR / names[family]), size)


def text(draw, x, y, string, size, color=INK, family="sans", anchor=None):
    draw.text((x, y), string, fill=color, font=font(size, family), anchor=anchor)


def round_box(draw, box, fill, radius=16, outline=None):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline)


def mm(value):
    return f"{int(value):+d}".replace("-", "−") + " mm"


def encoder(path):
    return subprocess.Popen(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )


@contextmanager
def sink(path):
    with encoder(path) as job:
        try:
            yield job.stdin
        finally:
            job.stdin.close()
        if job.wait():
            raise RuntimeError(f"Could not encode {path}")


def put(canvas, rgb, box, crop=None):
    image = Image.fromarray(rgb)
    if crop:
        image = image.crop(crop)
    x, y, w, h = box
    image = ImageOps.fit(image, (w, h), method=Image.Resampling.BILINEAR)
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w-1, h-1), radius=14, fill=255)
    canvas.paste(image, (x, y), mask)


def backdrop(setting, command, picked, scores):
    canvas = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(canvas)
    text(d, 44, 34, "THEONEWAM   /   FIXTURE A", 18, ACTIVE, "mono")
    text(d, 42, 63, f"{setting} close stop   ·   {mm(command)}", 46, INK, "serif")
    round_box(d, (1260, 48, 1555, 98), PANEL, 23, LINE)
    text(d, 1407, 73, "ISAAC SIM REPLAY", 18, MUTED, "mono", "mm")
    text(d, 44, 135, "WORKSPACE CAMERA", 16, MUTED, "mono")
    round_box(d, (998, 135, 1555, 474), PANEL, 18, LINE)
    text(d, 1024, 157, "Before pickup", 32, INK, "serif")
    text(d, 1026, 204, f"Sealed weighted scores  ·  seed 0  ·  {SLOTS[setting]}", 16, MUTED)
    text(d, 1453, 241, "V3", 15, ACTIVE, "mono", "ra")
    text(d, 1528, 241, "V2", 15, MUTED, "mono", "ra")
    for i, c in enumerate(COMMANDS):
        y = 267 + 47*i
        v3, v2 = (scores[method][c] for method in ("rvq-v3", "rvq-v2"))
        if c == picked:
            round_box(d, (1018, y-5, 1535, y+33), "#26372a", 9)
        text(d, 1027, y+3, mm(c), 20, ACTIVE if c == picked else INK, "bold")
        round_box(d, (1135, y+12, 1373, y+18), LINE, 3)
        width = max(2, int(238*v3))
        round_box(d, (1135, y+12, 1135+width, y+18), ACTIVE if c == picked else "#87a99a", 3)
        text(d, 1453, y+4, f"{v3:.3f}", 19, INK, "mono", "ra")
        text(d, 1528, y+4, f"{v2:.3f}", 19, MUTED, "mono", "ra")
    mode = "Sealed choice" if command == picked else "Alternate branch"
    color = ACTIVE if command == picked else AMBER
    text(d, 1026, 420, f"{mode}  ·  {mm(command)}", 22, color, "bold")
    text(d, 998, 502, "WRIST CAMERA", 16, MUTED, "mono")
    text(d, 1280, 502, "FIXTURE CAMERA", 16, MUTED, "mono")
    d.line((44, 818, 1555, 818), fill=LINE)
    text(d, 44, 847, "Recorded replay of the archived command   ·   15 fps video / 30 Hz control", 17, MUTED)
    text(d, 1555, 847, "24 / 35 mm guides", 17, MUTED, "mono", "ra")
    return canvas


def replay_frame(background, rgb, sample, events, phase, length, final_result, archived_result,
                 terminal_closeup=None):
    canvas = background.copy()
    put(canvas, rgb[:, :640], (44, 165, 918, 559), (0, 40, 630, 432))
    put(canvas, rgb[:, 640:1280], (998, 530, 269, 194), (75, 80, 564, 438))
    put(canvas, rgb[:, 1280:1920], (1280, 530, 275, 194), (66, 20, 574, 420))
    d = ImageDraw.Draw(canvas)
    if terminal_closeup is not None:
        d.rectangle((44, 131, 469, 161), fill=BG)
        text(d, 44, 135, "SETTLED FIXTURE CLOSE-UP", 16, AMBER, "mono")
        put(canvas, terminal_closeup, (44, 165, 918, 559), (450, 388, 850, 644))
        d = ImageDraw.Draw(canvas)
        round_box(d, (74, 573, 272, 620), "#1b2523", 12)
        text(d, 92, 584, "VISIBLE GAP", 19, AMBER, "bold")
        d.line((269, 574, 352, 473), fill=AMBER, width=4)
        d.ellipse((345, 466, 359, 480), fill=AMBER)
    tick = sample["tick"]
    thresholds = (0, events["lift_end"], events["arrival"], length)
    active_phase = sum(tick >= t for t in thresholds[1:3])
    for i, name in enumerate(SECTIONS):
        x = 44 + 310*i
        tone = ACTIVE if i == active_phase and phase == "play" else MUTED
        text(d, x, 752, name, 17, tone, "bold")
        round_box(d, (x, 785, x+298, 792), LINE, 3)
        fraction = min(1, max(0, (tick-thresholds[i]) / max(1, thresholds[i+1]-thresholds[i])))
        if fraction:
            round_box(d, (x, 785, x+max(2, int(298*fraction)), 792), ACTIVE, 3)
    if phase == "lead":
        headline, color = "Choice sealed", ACTIVE
    elif phase == "settled":
        headline = "FAIL · partial seat" if final_result == "partial_seat" else "Replay " + final_result
        color = ACTIVE if final_result == "seated" else AMBER
    else:
        headline, color = f"{tick / 30:05.1f} s", INK
    text(d, 998, 750, headline, 31, color, "bold")
    if phase == "settled" and final_result != archived_result:
        text(d, 998, 793, "Archived outcome: " + archived_result, 16, AMBER)
    q = sample["joints"]
    text(d, 1555, 765, f"Fingers  {1000*q[-2]:.1f} / {1000*q[-1]:.1f} mm", 16, MUTED, "mono", "rm")
    return canvas


def episode(folder, scene, observed):
    stem = folder.name
    provenance = read(folder / "provenance.json")
    command = str(provenance["command_mm"])
    setting = scene["setting"]
    seed = scene["seeds"]["0"]
    picked = seed["choices"]["rvq-v3"]["forecast"]["weighted"]
    scores = {arm: seed["scores"][arm]["forecast"]["weighted"] for arm in ("rvq-v3", "rvq-v2")}
    background = backdrop(setting, command, picked, scores)
    timeline = read(folder / "timeline.json")
    events = {e["event"]: e["tick"] for e in timeline["events"]}
    duration = events["settled"]
    result = observed[stem]
    terminal_closeup = None
    hold = HOLD
    if result == "partial_seat":
        with Image.open(folder / "terminal/settled-outcome.png") as final:
            terminal_closeup = np.array(final.convert("RGB"))
        hold = 69
    video = cv2.VideoCapture(str(folder / "cameras.mp4"))
    if round(video.get(cv2.CAP_PROP_FPS)) != FPS or round(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(timeline["frames"]):
        raise ValueError(f"Frame/encoder cadence differs for {stem}")
    first, last = None, None
    with sink(folder / "branch.mp4") as stream:
        for i, sample in enumerate(timeline["frames"]):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Dropped decoded frame {i} in {stem}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if i == 0:
                first = replay_frame(background, rgb, sample, events, "lead", duration, result, provenance["archived_label"])
                first.save(folder / "poster.jpg", quality=93)
                stream.write(first.tobytes() * LEAD)
            stage = "settled" if i == len(timeline["frames"])-1 else "play"
            last = replay_frame(background, rgb, sample, events, stage, duration, result, provenance["archived_label"],
                                terminal_closeup if stage == "settled" else None)
            stream.write(last.tobytes())
        stream.write(last.tobytes() * hold)
    video.release()
    print(stem, "complete", flush=True)
    return dict(setting=setting, command=command, scene_id=scene["scene_id"], replay_frames=len(timeline["frames"]),
                duration=(len(timeline["frames"])+LEAD+hold)/FPS, events=events, replay_result=result,
                archived_result=provenance["archived_label"])


def card(path, title, subline, kind):
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    for i, width in enumerate((13, 21, 34, 55, 89, 144)):
        d.rounded_rectangle((1060+62*i, 140+43*i, 1080+62*i, 770-29*i), radius=8,
                            fill=("#28433c" if i % 2 == 0 else "#223633"))
    text(d, 75, 105, "THEONEWAM     /     SIMULATED FIXTURE A", 21, ACTIVE, "mono")
    text(d, 72, 247, title[0], 74, INK, "serif")
    text(d, 72, 333, title[1], 74, INK, "serif")
    text(d, 77, 469, subline, 26, MUTED)
    text(d, 77, 761, "Original sealed forecast scores  ·  new matched motion replay", 22, MUTED)
    text(d, 77, 808, kind, 20, ACTIVE, "mono")
    with sink(path) as stream:
        for _ in range(42):
            stream.write(image.tobytes())


def render(only=None):
    cv2.setNumThreads(1)
    verify(DEST, read(DEST / "decisions.sha256.json"))
    report = read(OUT / "results/prepickup.json")
    observed = read(HERE / "replay-review-v2.json")["labels"]
    episodes = [folder for folder in sorted((HERE / "media").iterdir()) if folder.is_dir()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            folder.name: pool.submit(episode, folder, report["scenes"][read(folder / "provenance.json")["scene_id"]],
                                     observed)
            for folder in episodes if only is None or folder.name == only
        }
        chapter_rows = read(HERE / "media/chapters.json") if only else {}
        chapter_rows.update({name: future.result() for name, future in futures.items()})
    card(HERE / "media/intro.mp4", ("The choice", "before the move."),
         "One close stop. Two guide settings. Three candidate holds.", "SEED 0   /   MATCHED RESET 1")
    card(HERE / "media/outro.mp4", ("Chosen at IO.", "Partially seated."),
         "After release, the tab stayed raised near the yellow post.", "REPLAY OUTCOME   /   FAIL")
    order = ["media/intro.mp4", *[f"media/{c}/branch.mp4" for c in CHAPTERS], "media/outro.mp4"]
    concat = HERE / "media/film-order.txt"
    concat.write_text("\n".join("file '" + str(HERE / name) + "'" for name in order) + "\n")
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(concat), "-c", "copy", "-movflags", "+faststart",
                    str(HERE / "decision-replay.mp4")], check=True)
    (HERE / "media/chapters.json").write_text(json.dumps(chapter_rows, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--only", help="Re-encode one branch before rebuilding the assembled film")
    render(cli.parse_args().only)
