"""Check independently visible guide movement in the actual 128 px model input."""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training.world_model.dataset import _load_rgb

from .protocol import OUT, PYTHON, load_stage, read, record_command, seal, stage_root, verify, write

# Top faces of the unobstructed flank in the calibrated right-rack crop.
# The reference is the immediately adjacent steel surface.
UPPER = {"negative": (20, 48), "positive": (73, 101)}


def rgb128(path):
    return np.rint(_load_rgb(path).transpose(1, 2, 0) * 255).astype(np.uint8)


def landmarks(rgb):
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    measurements = {}
    for end, (x0, x1) in UPPER.items():
        contrast = luminance[41:46, x0:x1].mean(axis=0) - luminance[35:39, x0:x1].mean(axis=0)
        weights = np.maximum(contrast - 7, 0)
        if (weights > 0).sum() < 4 or weights.max(initial=0) < 8:
            raise ValueError(f"The upper {end} guide is unreadable")
        measurements[end] = [float(np.average(np.arange(x0, x1), weights=weights)), 43.0]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brass = cv2.inRange(hsv, (15, 52, 85), (37, 255, 255))
    y, x = np.nonzero(brass)
    if len(x) < 30:
        raise ValueError("The brass lip is unreadable")
    measurements["lip"] = [float(x.mean()), float(y.mean())]
    return measurements


def save_images(directory, pixels, points):
    image = Image.fromarray(pixels)
    image.save(directory / "nest-input-128.png")
    marked = image.resize((512, 512), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(marked)
    colors = {"negative": "#d72a54", "positive": "#124ece", "lip": "#57358e"}
    for name, (x, y) in points.items():
        color = colors[name]
        x, y = round(x * 4), round(y * 4)
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=color, width=3)
        draw.text((x - 16, y - 27), name, fill=color, stroke_width=1, stroke_fill="white")
    marked.save(directory / "nest-input-marked.png")


def inspect(folder):
    manifest, sessions = load_stage(folder, sources=True)
    arrays, measured = {}, {}
    captures = []
    errors = []
    symmetric = []
    for process in sessions:
        for order, job in enumerate(process["jobs"]):
            tid = job["trial_id"]
            rec = read(folder / "audit/attempts" / tid / "receipt.json")
            verify(folder, rec["files_sha256"])
            directory = folder / "captures" / tid
            pixels = rgb128(directory / "prepickup-nest-crop.png")
            key = (process["session_id"], job["setting"])
            arrays[key] = pixels
            points = {}
            try:
                points = landmarks(pixels)
                measured[key] = points
            except ValueError as error:
                # Frozen symmetric comparisons use matched-history RGB error.
                # The direct movement checks use every new-adapter capture.
                if process in sessions[:2]:
                    errors.append(f"{key}: {error}")
            save_images(directory, pixels, points)
            captures.append(dict(trial_id=tid, session_id=process["session_id"], reset_order=order,
                                 setting=job["setting"], points_px=points,
                                 frozen_symmetric_reference=job["symmetric_reference"]))
    checks = []
    repeats = {}
    if not errors:
        a, b, legacy_a, legacy_b = [session["session_id"] for session in sessions]
        for feature in ("negative", "positive", "lip"):
            repeats[feature] = max(float(np.linalg.norm(np.subtract(measured[a, setting][feature],
                                                                      measured[b, setting][feature])))
                                   for setting in ("OO", "IO", "OI", "II"))
            if repeats[feature] > 1.0:
                errors.append(f"Repeat-capture {feature} variation exceeded 1 pixel")
        contrasts = (("OO", "IO", "negative"), ("OO", "OI", "positive"),
                     ("IO", "II", "positive"), ("OI", "II", "negative"))
        for process in (a, b):
            for start, end, moved in contrasts:
                first, second = measured[process, start], measured[process, end]
                deltas = {feature: np.subtract(second[feature], first[feature]).tolist() for feature in first}
                direction = 1 if moved == "negative" else -1
                movement = deltas[moved][0] * direction
                passed = movement >= max(3.0, 4 * repeats[moved]) and all(
                    np.linalg.norm(delta) <= repeats[feature] + .75
                    for feature, delta in deltas.items() if feature != moved
                )
                checks.append(dict(session_id=process, comparison=[start, end], moved=moved,
                                   deltas_px=deltas, passed=bool(passed)))
        repeat_rgb = max(float(np.abs(pixel.astype(float) - arrays[b, setting]).mean())
                         for (session, setting), pixel in arrays.items() if session == a)
        compatibility_threshold = max(.50, repeat_rgb + .15)
        for actual, legacy in ((a, legacy_a), (b, legacy_b)):
            for setting in ("OO", "II"):
                mae = float(np.abs(arrays[actual, setting].astype(float) - arrays[legacy, setting]).mean())
                symmetric.append(dict(process=actual, reference_process=legacy, setting=setting,
                                      mean_rgb_difference=mae, threshold=compatibility_threshold,
                                      passed=mae <= compatibility_threshold))
    else:
        repeat_rgb = None
    files = sorted(str(path.relative_to(folder)) for path in folder.glob("captures/*/*") if path.is_file())
    outcome = dict(passed=not errors and all(row["passed"] for row in checks + symmetric),
                   startup=[manifest["capture"][key] for key in
                            ("startup_physics_ticks", "startup_render_frames", "reset_render_frames")],
                   captures=captures, repeat_position_variation_px=repeats, repeat_mean_rgb_difference=repeat_rgb,
                   symmetric=symmetric, contrasts=checks, errors=errors,
                   files_sha256=seal(folder, files))
    write(folder / "verification.json", outcome)
    print({key: outcome[key] for key in ("passed", "repeat_position_variation_px", "errors")})
    if not outcome["passed"]:
        raise SystemExit("Collector smoke check failed")


if __name__ == "__main__":
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.smoke", *sys.argv[1:]])
    inspect(stage_root("smoke"))
