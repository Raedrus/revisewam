"""Interactive local evidence viewer using the unchanged arrival sensor crop."""

from html import escape
from training.revision_v2.replay import camera
from training.revision_v2.sensors import resize
from training.revision_v22.contracts import check, load, digest, publish
from training.revision_v226_camera.readout import signed
from training.revision_v226_release.inspect import embed, table
from .protocol import REPORT, GOALS, source, registered
from . import score, rescore, factual, distortion, events, dispatch

HTML = REPORT / "inspect.html"
CSS = """
*{box-sizing:border-box}html{color-scheme:light}body{background:#f4f6f4;color:#162f39;margin:0;font:16px/1.52 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:38px 22px 70px}h1{letter-spacing:-.04em;font-size:clamp(30px,5vw,44px);line-height:1.1;margin:12px 0}
h2{font-size:24px;letter-spacing:-.02em;margin:32px 0 7px}p{max-width:84ch;margin:8px 0 18px}
small,.dim{color:#516671;font-size:14px}.eyebrow{font-size:12px;text-transform:uppercase;font-weight:750;letter-spacing:.14em;color:#006a65}
section,.tile,article,details{background:white;border:1px solid #d8e0df;border-radius:12px;padding:16px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.grid b{font-variant-numeric:tabular-nums;font-size:32px;display:block;line-height:1.22;color:#006961}
.grid span{font-size:14px}summary{font-weight:bold;cursor:pointer}details{margin:10px 0}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:12px}
.cardhead{display:flex;align-items:baseline;justify-content:space-between;padding-bottom:12px;gap:6px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0}img{border-radius:7px;width:100%;height:auto;display:block}figcaption{font-size:14px;margin-top:6px}
.good{color:#006961}.bad{color:#9c430d}strong{font-weight:700}.data{display:flex;justify-content:space-between;padding:5px 0;border-top:1px solid #e1e8e7;font-variant-numeric:tabular-nums;font-size:14px}
.note{background:#fff3df;border-left:4px solid #c17722;padding:12px 16px;margin:16px 0}.scroll{overflow:auto}
table{font-variant-numeric:tabular-nums;text-align:right;border-collapse:collapse;font-size:14px;width:100%;white-space:nowrap}
th,td{padding:9px;border-bottom:1px solid #e2eae9}th:first-child,td:first-child{text-align:left}th{font-size:12px;color:#47636c}
a{color:#006961}.bar{background:#e5f3f2;border-radius:3px;display:inline-block;vertical-align:middle;width:100px;text-align:left;margin-right:12px}.bar i{display:block;background:#267b78;border-radius:3px;height:8px}
@media(max-width:650px){main{padding:24px 12px}article,.tile,section{padding:12px}.grid{gap:6px}.grid b{font-size:23px}.grid span{font-size:12px}.grid small{font-size:11px}.bar{display:none}}
"""


def label(action):
    x, z = action
    return f"{x:+d} / {z}"


def render():
    measures = load(score.FILE)
    obs = signed(events.TRUTH)["route"]
    replay = signed(factual.PROOF)
    inv = signed(dispatch.RESULT)
    fixed = load(rescore.FILE)
    raw = registered()["route_fit"]
    check(
        replay["decisions"] == digest(dispatch.RESULT) and fixed["original"] == digest(score.FILE),
        "Different inspections",
    )
    cases = measures["post"]["bilinear"]["joint"]
    primary = fixed["reset"]["four"]["bilinear"]["combined"]
    target = cases["repeats"]
    lookup = {r["slot"]: i for i, r in enumerate(obs)}
    parents = sorted({r["parent"] for r in obs})
    elements = [
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ReviseWAM · Grip transfer</title><style>'
        + CSS
        + "</style><main>",
        '<div class="eyebrow">ReviseWAM 2.2.6 &nbsp; / &nbsp; I-06 &nbsp; / &nbsp; Offline replay</div><h1>Same command, different outcome</h1>',
        "<p>On three separate practice groups, the scorer ranked grasps accurately when their commands differed. It struggled to distinguish smaller differences between repeats of the same command.</p>",
        '<div class="grid"><div class="tile"><small>Different commands</small><b>57 / 58</b><span>Pairs ordered correctly</span></div><div class="tile"><small>Repeated command</small><b>1 / 4</b><span>Correct with a shared rack image</span></div><div class="tile"><small>Exact goal matches</small><b>7 / 42</b><span>Historical GRASP sequences replayed</span></div></div>',
        '<div class="note">The endpoint is gripper opening followed by clear withdrawal. The model did not control the original trials. No new placement or seating test was run.</div>',
        '<h2>What the wrist camera saw</h2><p>Every contrasting repeat used 0 mm offset and 13 mm height. The two images show the actual reader inputs at handoff. Positive differences mean the model favored the grip that later cleared. The shared-image test averages the two ways of holding the rack photograph fixed.</p><div class="panels">',
    ]

    def picture(i, yes):
        case = obs[i]
        check(raw[i]["slot"] == case["slot"] and case["joint"] == yes, "Incorrect caption")
        f = source(raw[i], ["arrival-wrist.png"])
        im = resize(camera(f / "arrival-wrist.png"), (384, 307, 896, 538))
        text = "Cleared" if yes else "Withheld opening"
        return (
            "<figure>"
            + embed(im, text)
            + f'<figcaption><strong class="{"good" if yes else "bad"}">{text}</strong><br>Group {1+parents.index(case["parent"])} · Run {i+1:02d}</figcaption></figure>'
        )

    for l, pair in enumerate(target["items"]):
        i, j = lookup[pair["win"]], lookup[pair["miss"]]
        check(
            obs[i]["goal"] == obs[j]["goal"] == [0, 13] and obs[i]["layout"] == obs[j]["layout"],
            "Invalid pair",
        )
        rack = escape(obs[i]["layout"])
        elements.append(
            f'<article><div class="cardhead"><strong>Pair {l+1} · {rack} rack</strong><small>0 / 13 mm</small></div><div class="pair">'
            + picture(i, True)
            + picture(j, False)
            + '</div><p class="dim">Forecast difference in percentage points</p>'
        )
        for name, value in (
            ("Own photos", pair["factual"]),
            ("Shared rack photo", pair["common_station"]),
            (
                "Hand-only control",
                measures["post"]["hand"]["joint"]["repeats"]["items"][l]["common_station"],
            ),
        ):
            elements.append(
                f'<div class="data">{name}<strong class="{"good" if value>0 else "bad"}">{value*100:+.3f}</strong></div>'
            )
        elements.append("</article>")
    elements.append(
        '</div><p class="dim">These four comparisons use six runs, including two shared across comparisons. All four models assigned each pair to a single grip group. No pair supplied evidence about failed withdrawal after opening.</p>'
    )
    elements.append(
        "<h2>Where the release estimate changes</h2><p>Lower Brier score is better. All rows use the same 42 factual commands and the bilinear scorer. The before-pickup rows use predicted holds. The handoff rows isolate the effect of compressing a measured hold.</p>"
    )
    reprs = load(distortion.FILE)["metrics"]
    values = [
        ("Handoff", "Continuous measured grip", reprs["observed"]["bilinear"]["brier"]),
        (
            "Handoff",
            "Nearest of four measured grips",
            reprs["observed_nearest_cell"]["bilinear"]["brier"],
        ),
        ("Before pickup", "Four groups and combined dynamics", primary["brier"]),
        (
            "Before pickup",
            "Continuous grip and combined dynamics",
            fixed["reset"]["continuous"]["bilinear"]["combined"]["brier"],
        ),
        (
            "Before pickup",
            "Continuous grip from command alone",
            fixed["reset"]["continuous"]["bilinear"]["command"]["brier"],
        ),
    ]
    elements.append(
        "<section>"
        + table(
            ["Evidence time", "Grip input", "Brier ↓"],
            [
                [a, b, f'<span class="bar"><i style="width:{v*600:.2f}%"></i></span>{v:.5f}']
                for a, b, v in values
            ],
        )
        + "</section>"
    )
    elements.append(
        "<h2>All 42 starts</h2><p>Each line refers to a recorded action. The model scored all seven arguments before learning the assigned command. Both probability columns refer to the recorded command, conditional on handoff. A dash means the model preferred another action and no command sequence is credited. Offsets and heights are in millimetres.</p>"
    )
    for k, g in enumerate(parents):
        lines = []
        order = sorted(
            [i for i, r in enumerate(obs) if r["parent"] == g],
            key=lambda i: (obs[i]["layout"], obs[i]["goal"]),
        )
        for i in order:
            r = obs[i]
            sel = inv["records"][i]["selected"]
            tick = replay["items"][i]["commands"]
            check(
                sel == primary["choice"]["choices"][i] and (tick > 0) == (r["goal"] == GOALS[sel]),
                "Different action",
            )
            lines.append(
                [
                    f'{i+1:02d} · {r["layout"]}',
                    label(r["goal"]),
                    label(GOALS[sel]),
                    f'{primary["diagonal"][i]:.2%}',
                    f'{cases["diagonal"][i]:.2%}',
                    "Clear" if r["joint"] else "Withheld",
                    str(tick) if tick else "—",
                ]
            )
        elements.append(
            f'<details{" open" if k==0 else ""}><summary>Group {k+1} · {len(order)} recorded starts</summary>'
            + table(
                ["Run", "Assigned", "Preferred", "Before", "Handoff", "Observed", "Ticks"], lines
            )
            + "</details>"
        )
    elements.append(
        '<p class="dim">The archived tasks use Candidate B with the center stop. A separate preference order for each layout can explain all six winnable menus. <a href="README.md">Study notes</a> · <a href="commands.json">Control receipts</a> · <a href="measurements.json">Original measurements</a> · <a href="corrected-reset-metrics.json">Corrected arithmetic</a></p></main></html>'
    )
    return "".join(elements).encode()


if __name__ == "__main__":
    publish(HTML, render())
