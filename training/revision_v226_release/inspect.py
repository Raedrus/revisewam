"""Local inspection of immutable sensor forecasts. No network requests or outcome editing."""

import base64
import cv2
import numpy as np
from training.revision_v22.contracts import check, load, publish, digest
from training.revision_v21.views import Views21
from training.revision_v2.replay import camera
from training.revision_v2.sensors import resize
from training.revision_v226.provenance import PRIOR, OUT
from training.revision_v226_camera import protocol, sources, metrics
from training.revision_v226_camera.readout import signed
from .score import facts, SOURCE, REPORT, SCORES, probability, ARMS
from .shortcuts import OUT as CONTROLS

HTML = REPORT / "inspect.html"
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f2;color:#183433;font:16px/1.48 system-ui,sans-serif}
main{max-width:1090px;margin:auto;padding:38px 22px 65px}h1{font-size:clamp(28px,5vw,42px);letter-spacing:-.04em;line-height:1.12;margin:.35em 0}
h2{margin:32px 0 8px;font-size:23px;letter-spacing:-.02em}p{max-width:83ch;margin:8px 0 16px}
small,.hint{color:#47615f;font-size:14px}.tag{text-transform:uppercase;letter-spacing:.13em;font-weight:750;font-size:12px;color:#096b64}
.gallery,.cards{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
figure,.cards article,details,.paper{background:white;border:1px solid #d4dfdb;border-radius:10px;margin:0;padding:15px}
.gallery{max-width:740px}figure img{width:100%;display:block;border-radius:5px}figcaption{margin-top:8px;font-size:14px}
b{font-size:26px;display:block;color:#12635d;font-variant-numeric:tabular-nums}summary{font-weight:650;cursor:pointer}
details{margin-top:12px}table{border-collapse:collapse;font-size:14px;text-align:right;min-width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:9px;border-bottom:1px solid #dfe5e2}td:first-child,th:first-child{text-align:left}th{font-size:12px;color:#43605d;font-weight:680}
td img{vertical-align:middle;display:block;width:74px;height:74px;border-radius:4px}
label{display:inline-block;padding:2px 9px;background:#e3f2ee;border-radius:12px;color:#166859;font-size:12px}
label.fail{background:#ffefe1;color:#834114}.scroll{overflow-x:auto}td strong{font-weight:700;color:#154d49}
.callout{border-left:4px solid #ac662e;background:#fff4e7;padding:13px 17px;margin:20px 0}a{color:#08685f}
@media(max-width:540px){main{padding:20px 12px}details,.paper{padding:11px}.gallery{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr 1fr}b{font-size:22px}}
"""


def embed(rgb, text):
    ok, out = cv2.imencode(
        ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 5]
    )
    check(ok, "Lossless encoding")
    return (
        '<img alt="'
        + text
        + '" src="data:image/png;base64,'
        + base64.b64encode(out).decode()
        + '">'
    )


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + x + "</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + v + "</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


def render():
    stats = load(SCORES)
    old = load(CONTROLS)
    demo = load(metrics.STATS)
    check(old["scores"] == digest(SCORES) and demo["unique"] == 72, "Changed populations")
    source = signed(SOURCE)
    tags = {r["slot"]: r for r in load(PRIOR / "practice.json")["rows"] if r["role"] == "B_old_fit"}
    starts = load(protocol.REG)["rows"]
    parts = [
        '<!doctype html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ReviseWAM · Release inspection</title><style>'
        + STYLE
        + "</style><main>",
        '<div class="tag">ReviseWAM 2.2.6 &nbsp; / &nbsp; Sensor diagnostics</div><h1>What changes the release forecast?</h1>',
        "<p>Two separate studies examine the old camera response and a new grip–fixture interaction. Every probability below concerns opening and clear withdrawal. Physical seating remains unknown.</p>",
        '<section class="cards"><article><small>Fresh camera exposures</small><b>72 / 72</b>Same preferred grasp</article><article><small>Historical release events</small><b>16 / 56</b>Opened and cleared</article><article><small>Interaction ranking</small><b>72 / 76</b>Correct paired orderings</article><article><small>Robot updates</small><b>0</b>Frozen skill library</article></section>',
        '<h2>01 &nbsp; Fresh stationary cameras</h2><p>First capture of the same free pickup on the two original racks. The images show the rectified station as it entered the vision pipeline. Across six reset positions, two preparations and three exposures, the six frozen variants always preferred −12 mm at a height of 13 mm. No command was issued.</p><div class="gallery">',
    ]
    for layout in ("IO", "OI"):
        r = next(
            a
            for a in starts
            if a["group"] == starts[0]["group"] and a["layout"] == layout and a["mode"] == "free"
        )
        obs = sources.read(r["slot"], 0)
        parts.append(
            "<figure>"
            + embed(Views21.observe(obs.workspace, obs.wrist).nest, layout + " station at rest")
            + "<figcaption>Original rack · "
            + layout
            + "</figcaption></figure>"
        )
    parts.append(
        "</div><h2>02 &nbsp; Historical placement training records</h2><p>These records use the earlier fixture with a center stop. Each model learned from three reset groups and predicted the fourth. Lower Brier score and log loss are better. The ranking compares an observed clear withdrawal with a miss on the same rack and reset.</p>"
    )
    rows = []
    for arm in ARMS:
        m = stats["arms"][arm]
        x = m["joint"]
        rows.append(
            [
                arm.capitalize(),
                f'{x["brier"]:.4f}',
                f'{x["logloss"]:.4f}',
                f'{m["same_rack_ranking"]["credit"]:g} / 76',
                f'{old["controls"][arm]["one_station"]["rate"]:.1%}',
            ]
        )
    parts.append(
        '<div class="paper">'
        + table(["Model", "Brier ↓", "Log loss ↓", "Pair credit", "One shared rack image"], rows)
        + "</div>"
    )
    parts.append(
        '<div class="callout"><strong>What the ranking leaves open</strong><br>A hindsight ordering per rack covers 76 of 76 comparisons. Only 8 of 84 same-command, same-rack pairs had different outcomes. A policy could rely on recognizing the command and rack.</div>'
    )
    parts.append(
        "<h2>03 &nbsp; Inspect all 56 predictions</h2><p>Expand a group to compare the arrival wrist crop and the sensor event. Scores are percentages. The host adds the original goal and layout after predictions are sealed. The goal shows offset and height in millimetres.</p>"
    )
    for k, ((parent, y, layout, grid), fold) in enumerate(
        zip(facts(), source["folds"], strict=True)
    ):
        check(parent == fold["parent"], "Group mismatch")
        ids = [source["inputs"][i] for i in fold["held"]]
        prob = {a: probability(np.array(grid[a]))[..., 2].diagonal() for a in ARMS}
        parts.append(
            "<details"
            + (" open" if k == 0 else "")
            + f"><summary>Group {k+1} &nbsp; · &nbsp; {int(y[:,2].sum())} clear of 14 &nbsp; · &nbsp; {parent[:10]}</summary>"
        )
        for rack in ("IO", "OI"):
            rows = []
            for i in sorted(
                np.flatnonzero(layout == rack), key=lambda i: tags[ids[i]["slot"]]["goal"]
            ):
                slot = ids[i]["slot"]
                x, z = tags[slot]["goal"]
                path = OUT / "practice" / slot
                check(
                    digest(path / "seal.json") == ids[i]["raw"]
                    and digest(path / "arrival-wrist.png")
                    == load(path / "seal.json")["arrival-wrist.png"],
                    "Stale wrist crop",
                )
                pix = resize(camera(path / "arrival-wrist.png"), (384, 307, 896, 538))
                event = (
                    "<label>Clear</label>"
                    if y[i, 2]
                    else '<label class="fail">'
                    + ("Withdrawal failed" if y[i, 0] else "Withheld")
                    + "</label>"
                )
                rows.append(
                    [
                        embed(pix, f"Group {k+1} measured hold at {x} and {z} mm"),
                        f"{x:+d} / {z}",
                        event,
                        *[f"{prob[a][i]:.1%}" for a in ARMS],
                    ]
                )
            parts.append(
                f"<h3>{rack} rack</h3>"
                + table(["Wrist", "Goal", "Observed", *[a.capitalize() for a in ARMS]], rows)
            )
        parts.append("</details>")
    parts.append(
        '<p class="hint">Four historical training groups. No new placement trial, model promotion, or claim of successful seating. <a href="metrics.json">Scores</a> · <a href="shortcuts.json">Shortcut checks</a> · <a href="../revision-v226-camera-20261216/measurements.json">Camera checks</a></p></main></html>'
    )
    return "".join(parts).encode()


if __name__ == "__main__":
    publish(HTML, render())
