"""Render a static, self-contained inspection view from the closed reports."""

from training.revision_v22.contracts import load, digest, check, publish
from .run import REPORT

STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1050px;padding:clamp(16px,5vw,54px);
font:16px/1.45 system-ui,sans-serif;color:#182739;background:#f8f8f5}h1{margin:10px 0;font-size:clamp(27px,4vw,44px);
letter-spacing:-.035em;line-height:1.08}p{max-width:78ch}strong,small{font-weight:650}.tag{font-size:12px;
font-weight:700;letter-spacing:.1em;color:#27645d}.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(184px,1fr));gap:10px}
.pair div,details{background:white;border:1px solid #dce0dd;border-radius:9px;padding:15px 18px}
b{font-variant-numeric:tabular-nums;display:block;font-size:27px;color:#186359}h2{font-size:21px;
margin-top:30px}summary{cursor:pointer;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
summary:before{content:'＋';color:#307067}details[open] summary:before{content:'−'}details{margin:9px 0}
summary span{flex:1;min-width:170px;font-variant-numeric:tabular-nums}summary small{color:#496273}
summary .varies{color:#a4471f}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px;
font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:right;border-bottom:1px solid #e8ecea}
th:first-child{text-align:left}td.mark{color:#14564d;font-weight:700;background:#e0f2ec;box-shadow:inset 0 -3px #277869}
th{font-weight:600}a{color:#1c6961}footer,.note{color:#536270;font-size:14px}
.scroll{overflow-x:auto}meter{display:block;width:100%;height:11px;accent-color:#136557}
@media print{details{break-inside:avoid}body{max-width:none}.scroll{overflow:visible}table{font-size:10px}td,th{padding:4px}}
"""


def render(root=REPORT):
    x, y, z = [load(root / (name + ".json")) for name in ("reset", "stability", "fixture_probe")]
    check(
        y["reset"] == z["reset"] == digest(root / "reset.json")
        and z["analysis"] == digest(root / "stability.json"),
        "Detached display",
    )
    same = y["same_setup"]
    n = same["directed_crossings"]
    stats = [
        (same["pickup_changed"], "Pickup forecast"),
        (same["response_changed"], "Fixture response"),
        (z["same_setup"]["local_rgb_only_changes"], "Local RGB alone"),
        (z["same_setup"]["dino_only_changes"], "DINOv2 tokens alone"),
    ]
    cards = "".join(
        f'<div>{name}<b>{k} / {n}</b><meter min="0" max="{n}" value="{k}"></meter></div>'
        for k, name in stats
    )
    labels = [f"{a:+g}, {b:g}" if a else f"0, {b:g}" for a, b in x["panel"]]
    details = []
    for j, g in enumerate(y["setups"]):
        rows = []
        for pos, i in enumerate(g["indices"]):
            r = x["records"][i]
            values = r["values"]
            check(
                values.index(max(values)) == r["chosen"] == g["choices"][pos],
                "Different display winner",
            )
            ranking = sorted(values, reverse=True)
            cells = "".join(
                '<td class="{}" title="{:.15g}">{:.7f}</td>'.format(
                    "mark" if k == r["chosen"] else "", v, v
                )
                for k, v in enumerate(values)
            )
            rows.append(
                f'<tr><th><a href="journals/reset/{i:02d}.jsonl">View {i:02d}</a></th>{cells}'
                f"<td>{ranking[0]-ranking[1]:.2e}</td></tr>"
            )
        picks = " · ".join(labels[k] for k in g["choices"])
        status = "Same choice" if g["stable"] else "Choice changed"
        header = "".join(f"<th>{k}</th>" for k in labels)
        details.append(f"""<details {'open' if j==0 else ''}><summary>
        <strong>Parent {g['draw']+1} / {g['layout']}</strong><span>{picks}</span>
        <small class="{'varies' if not g['stable'] else ''}">{status}</small></summary>
        <div class="scroll"><table><thead><tr><th>Offset, height</th>{header}<th>Top gap</th></tr></thead>
        <tbody>{''.join(rows)}</tbody></table></div></details>""")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
    content="width=device-width,initial-scale=1"><title>ReviseWAM · Reset replay</title><style>{STYLE}</style>
    <main><div class="tag">REVISEWAM 2.2.6 &nbsp; / &nbsp; OFFLINE SENSOR REPLAY</div>
    <h1>How stable is the grasp choice?</h1>
    <p>Across four archived camera captures of each setup, the frozen neural model chose the same grasp in
    <strong>{y['stable_setups']} of 8 setups</strong>. Its preferred offset was −12 mm on {x['selected']['0']} of 32 views.
    The model predicted opening and clear withdrawal. These scores cannot establish successful seating.</p>
    <h2>How often one input changed the choice</h2><div class="pair">{cards}</div>
    <p class="note">Each capture was paired with the three others from the same setup, in both directions.
    These 96 comparisons share four original reset parents. Hybrid inputs isolate model sensitivity and may fall
    outside its training distribution. The two fixture inputs can interact, so their counts need not add up.</p>
    <h2>Inspect the seven candidate grasps</h2>
    <p>Expand a row to compare all four captures. Each pair gives offset and height in millimeters.
    Green marks the chosen grasp at full precision. The final column shows the difference between the two best scores.
    View links open the decision and mock command log.</p>
    {''.join(details)}
    <footer>Four parents × two racks × four observations. Frozen historical components, no new execution.
    <a href="reset.json">Forecasts</a> · <a href="stability.json">Paired analysis</a> ·
    <a href="fixture_probe.json">Fixture inputs</a> · <a href="README.md">Full report</a></footer></main></html>"""
    return html.encode()


if __name__ == "__main__":
    publish(REPORT / "replay.html", render())
