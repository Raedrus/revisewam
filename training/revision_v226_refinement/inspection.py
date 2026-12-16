"""Read-only offline view of signed decisions with one factual branch per exposure."""

from handoff.check_v226_refinement import REPORT, parent, inspect, read, signed, PANEL
from html import escape

HTML = REPORT / "inspect.html"
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#183037;font:16px/1.48 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:40px 20px 65px}h1,h2,p{margin:0 0 12px}
h1{font-size:clamp(28px,4.7vw,44px);letter-spacing:-.045em;line-height:1.14}h2{font-size:23px;margin-top:32px;letter-spacing:-.024em}
p{max-width:84ch}a,small{color:#12665f}small{display:block;font-weight:730;letter-spacing:.12em;font-size:12px;text-transform:uppercase;margin-bottom:10px}
aside{background:#f8eedb;border-left:4px solid #b57924;padding:13px 16px;margin:18px 0;color:#573e19}
section,article{padding:18px;background:white;border:1px solid #d7dfdf;border-radius:12px;margin-top:14px;overflow:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}
tr{border-bottom:1px solid #e5eaea}tr:last-child{border:none}
td,th{padding:9px;text-align:right}td:first-child,th:first-child{text-align:left}th{font-size:13px;color:#496268}
td:nth-child(2){min-width:118px}td.bar{background:linear-gradient(to right,#dce6ef var(--w),transparent var(--w)) no-repeat center left;background-size:100% 68%}
td.win{font-weight:bold;color:#065c55;background:#d5efe9}b{color:#075e56}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}select,button{font:inherit;color:inherit;border-radius:7px;border:solid 1px #b4c4c4;background:white;padding:6px 10px;max-width:100%}
button{cursor:pointer}button:hover,button:focus{background:#e6f6f2}article p,footer{font-size:14px;color:#445e62}footer{padding-top:18px}
@media(max-width:640px){main{padding:24px 12px}td,th{padding:6px}article,section{padding:10px}th{max-width:105px}table{font-size:13px}}
"""
SCRIPT = """
const choice=document.querySelector("select"), entries=[...document.querySelectorAll("article")];
function show(i){choice.selectedIndex=(i+entries.length)%entries.length;entries.forEach((e,j)=>e.hidden=j!==choice.selectedIndex)}
choice.onchange=()=>show(choice.selectedIndex);
document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(choice.selectedIndex+Number(b.value)));
show(choice.selectedIndex)
"""


def goal(i):
    x, z = PANEL[i]
    return f"{x:+d} / {z}" if x else f"0 / {z}"


def render():
    facts = inspect()
    menus = signed(REPORT / "choices.json")["menu"]
    metrics = read(REPORT / "metrics.json")["heads"]["bilinear"]
    outcomes = signed(parent.REPORT / "observed-events.json")["route"]
    commands = signed(REPORT / "commands.json")["items"]
    b = metrics["baselines"]
    variants = metrics["forecasts"]["combined"]
    case = variants["scene"]
    changes = {s["row"]: s for s in case["versus"]["old_combined"]["changed_rows"]}
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>ReviseWAM · Grip refinement</title><style>" + STYLE + "</style><main>",
        "<small>ReviseWAM &nbsp; / &nbsp; 2.2.6 &nbsp; / &nbsp; I-07 &nbsp; · &nbsp; Recorded practice</small>",
        "<h1>Did finer grip predictions change the grasp?</h1>",
        "<p>All <b>42 choices</b> matched the continuous command-only grip forecast. The refined model changed four choices from the original four-group forecast. All four came from the same setup on rack IO.</p>",
        "<aside>Every image has one executed grasp. The outcome is gripper opening followed by clear withdrawal. These records cannot establish seating or a fresh physical gain.</aside>",
        "<h2>Release prediction on the executed grasp</h2><p>Lower loss is better. The same frozen scorer sees the rack image in every row. “Command only” describes how the grip is predicted.</p>",
        "<section><table><thead><tr><th>Grip forecast</th><th>Brier ↓</th><th>Log loss ↓</th><th>Choices matching refinement</th></tr></thead><tbody>",
    ]
    for name, arm in (
        ("Original four groups", b["old_combined"]),
        ("Refined with scene", case),
        ("Refined with restricted inputs", variants["restricted"]),
        ("Refined with shuffled evidence", variants["shuffled"]),
        ("Command within each group", variants["command"]),
        ("Continuous with scene", b["continuous_combined"]),
        ("Continuous command only", b["continuous_command"]),
    ):
        loss = arm["conditional"]
        n = sum(i == j for i, j in zip(arm["choices"], case["choices"], strict=True))
        bar = 100 * loss["brier"] / 0.16
        parts.append(
            f'<tr><td>{name}</td><td class="bar" style="--w:{bar:.1f}%">{loss["brier"]:.5f}</td><td>{loss["logloss"]:.5f}</td><td>{n} / 42</td></tr>'
        )
    parts += [
        "</tbody></table></section><h2>Inspect the seven candidates</h2>",
        "<p>Scores below include the common transport probability. Green shows the maximum in each column. A dash means that action was unobserved on this exact image. Offset and height are in mm.</p>",
        '<div class="controls"><label for="start">Start</label><select id="start">',
    ]
    for i, r in enumerate(outcomes):
        tag = " · changed" if i in changes else " · matched log" if commands[i]["same_goal"] else ""
        sel = " selected" if i == min(changes) else ""
        parts.append(
            f'<option{sel}>{i+1:02d} · {escape(r["layout"])} · {r["parent"][:8]}{tag}</option>'
        )
    parts.append(
        '</select><button value="-1">Previous</button><button value="1">Next</button></div>'
    )
    for i, (r, log) in enumerate(zip(outcomes, commands, strict=True)):
        cols = [
            menus["baseline"][0][0][i],
            menus["scores"][0][0][3][i],
            menus["scores"][0][0][-1][i],
            menus["point"][0][1][i],
        ]
        parts.append(
            f'<article><small>Start {i+1:02d} · {escape(r["layout"])} · {r["parent"][:8]}</small>'
        )
        if i in changes:
            x = changes[i]
            parts.append(
                f'<p>The nominal comparison reuses starts {x["previous_match"]+1} and {x["current_match"]+1}. These two branches were captured separately. No rescue can be credited on this image.</p>'
            )
        parts.append(
            "<table><thead><tr><th>Offset / height</th><th>Original</th><th>Restricted</th><th>Refined</th><th>Command only</th><th>Recorded event</th></tr></thead><tbody>"
        )
        for j in range(7):
            parts.append(f"<tr><td>{goal(j)}</td>")
            for s in cols:
                c = ' class="win"' if j == s.index(max(s)) else ""
                parts.append(f"<td{c}>{s[j]:.4f}</td>")
            observed = (
                ("Cleared" if r["joint"] else "Opening withheld") if log["recorded"] == j else "—"
            )
            parts.append(f"<td>{observed}</td></tr>")
        detail = (
            f'{log["commands"]} GRASP commands verified on the matched recording.'
            if log["same_goal"]
            else "The selected command differs from the executed grasp. Only the first mock command is available."
        )
        parts.append(
            f'</tbody></table><p><b>Selected {goal(log["selected"])}.</b> {detail}</p></article>'
        )
    parts.append(
        f'<footer>{facts["matches"]} matching recordings · {facts["grasp_ticks"]:,} GRASP commands verified · No live runs. &nbsp; <a href="README.md">Read the analysis</a> · <a href="../revision-v226-transfer-20261216/inspect.html">See the wrist images</a></footer></main><script>{SCRIPT}</script></html>'
    )
    return "".join(parts).encode()


if __name__ == "__main__":
    with HTML.open("xb") as stream:
        stream.write(render())
