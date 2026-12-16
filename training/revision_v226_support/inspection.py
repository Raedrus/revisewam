"""Interactive, post-lock comparison of raw wrist crops and all condition-matched measurements."""

import base64
import cv2
from training.revision_v2.replay import camera
from training.revision_v22.contracts import check, load, digest, publish, serial
from training.revision_v226_camera.readout import signed
from . import registration as reg, measure, results, before

HTML = reg.REPORT / "inspect.html"

STYLE = """
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:#182e35;margin:0;background:#f2f6f5}
main{max-width:1040px;margin:auto;padding:36px 20px 64px}a{color:#095f59}small,.sub{font-size:14px;color:#4b636a}
h1{font-size:clamp(27px,4.8vw,43px);line-height:1.08;letter-spacing:-.043em;margin:9px 0 16px}
h2{font-size:23px;letter-spacing:-.021em;margin:28px 0 3px}p{margin:8px 0 14px;max-width:85ch}
header{font-size:12px;letter-spacing:.15em;text-transform:uppercase;color:#07635f;font-weight:bold}
aside{border-left:4px solid #a45922;background:#fcf0df;color:#5d381c;padding:12px 16px;margin:16px 0}
.tiles,.photos{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.tiles>b,.photos figure,section{background:white;border:1px solid #d1dddb;border-radius:12px;padding:14px}
.tiles b{font-size:27px;color:#086660;line-height:1.3;font-variant-numeric:tabular-nums}
.tiles span{font-size:14px;display:block;color:#465e65;font-weight:500}
section{margin:12px 0 18px;overflow:auto}
table{text-align:right;width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;border-bottom:1px solid #e0e9e7}th{font-size:13px;color:#486368}
td:first-child,th:first-child{text-align:left}tr:last-child td{border:none}
button,select{border:1px solid #b8cdcb;background:white;border-radius:7px;font:inherit;padding:6px 10px;color:#183037}
button{cursor:pointer}button:hover,button[aria-pressed=true]{background:#07615c;color:white}nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 0}
nav span{font-size:14px;color:#4b636a}.chart td{padding:5px 7px}.chart button{display:block;min-width:100px;width:100%;font-variant-numeric:tabular-nums}
.shift{background:linear-gradient(to right,transparent 49.8%,#b7c5ca 49.8%,#b7c5ca 50.2%,transparent 50.2%);position:relative;min-width:126px;height:33px}
.shift i{position:absolute;top:7px;height:19px;opacity:.9;border-radius:2px}.shift span{position:relative;display:block;text-align:center;line-height:33px;font-weight:bold}
.pos{background:#8dd4c3}.neg{background:#f2c28f}.off{color:#6c767b;text-align:center;font-size:12px}
figure{margin:0;min-width:0}.photos figure{padding:10px;font-size:14px}.photos img{width:100%;display:block;aspect-ratio:512/231;margin:8px 0;border-radius:6px}
.placeholder{background:#eef2f1;aspect-ratio:512/231;display:grid;place-items:center;margin:8px 0}
figcaption{line-height:1.5;font-variant-numeric:tabular-nums}footer{font-size:14px;color:#486368}
@media(max-width:750px){.tiles,.photos{grid-template-columns:1fr 1fr}.tiles>b{padding:10px}main{padding:26px 12px}section{padding:7px}td,th{padding:6px}.chart td{padding:3px}}
"""
SCRIPT = """
const $=s=>document.getElementById(s),fmt=(x,n=2)=>x==null?'—':x.toFixed(n),goal=g=>(g[0]>0?'+':'')+g[0]+' / '+g[1];
const fields={z:'Height Z (mm)',x:'Lengthwise X (mm)',y:'Lateral Y (mm)',pitch:'Long-axis elevation (°)',gap:'Jaw gap (mm)'};
let selected=0,field='z',rack='IO';
function eligible(b){return b.accepted && b.match.eligible && b.fields[field]}
function reason(b){
  if(b.match.reason)return 'Interrupted';
  if(!b.match.eligible)return 'Unmatched';
  if(!b.accepted)return 'Gate declined';
  if(!b.fields[field])return 'Unresolved';
  return '';
}
function draw(){
 const all=data.blocks.filter(b=>b.layout===rack),scale=Math.max(1,...all.map(b=>Math.abs(b.fields[field]?.difference||0)));
 const bar=b=>{if(reason(b))return '<div class="off">'+reason(b)+'</div>';
 const d=b.fields[field].difference,w=46*Math.abs(d)/scale,left=d<0?50-w:50;
 return '<div class="shift"><i class="'+(d>=0?'pos':'neg')+'" style="left:'+left+'%;width:'+w+'%"></i><span>'+(d>0?'+':'')+fmt(d)+'</span></div>'};
 let rows='';
 for(let i=0;i<7;i++){
   const pair=[all[i],all[i+7]],q=pair.map(b=>eligible(b)?b.fields[field].nominal.sign:null);
   const answer=q.includes(null)?'Unknown':(q[0]&&q[0]===q[1]?'Separated':'No');
   rows+='<tr><td><button aria-pressed="'+(i===selected)+'" onclick="selected='+i+';draw()">'+goal(pair[0].goal)+'</button></td><td>'+bar(pair[0])+'</td><td>'+bar(pair[1])+'</td><td>'+answer+'</td></tr>'
 }
 $('cells').innerHTML=rows;
 $('info').textContent='Both repeat ranges must stay at least '+data.thresholds[field]+(field==='pitch'?'°':' mm')+' apart, in the same direction on both setups. Positive values mean higher readings with supports.';
 const b=all[selected+7*Number($('setup').value)],m=b.fields[field];
 $('choice').textContent='Rack '+rack+'   ·   '+goal(b.goal)+' mm   ·   Setup '+(b.parent+1);
 $('subtitle').textContent=reason(b)||('Mean change '+fmt(m.difference)+(field==='pitch'?'°':' mm')+'   ·   Difference between repeats '+fmt(m.within[0])+' free and '+fmt(m.within[1])+' supported.');
 $('photos').innerHTML=b.indices.map((i,j)=>{
    const v=data.hands[i],img=v.img?'<img alt="Recorded arrival wrist crop" src="data:image/jpeg;base64,'+v.img+'">':'<div class="placeholder">No hand image</div>';
    return '<figure><b>'+(j<2?'Free':'Supported')+' · Take '+(1+j%2)+'</b>'+img+'<figcaption>'+fields[field]+'<br><b>'+fmt(v[field])+'</b><br><small>Attempt '+(i+1)+' · '+v.status+'</small></figcaption></figure>'
 }).join('')
}
$('field').onchange=e=>{field=e.target.value;draw()};$('setup').onchange=draw;$('rack').onchange=e=>{rack=e.target.value;draw()};draw()
"""


def image(o):
    if o["hand"] is None:
        return dict(status="interrupted" if o["status"] == "interrupted" else "stopped")
    f = reg.STORE / o["slot"]
    path = f / "arrival-wrist.png"
    check(
        digest(f / "seal.json") == o["seal"] and digest(path) == load(f / "seal.json")[path.name],
        "Wrong wrist crop",
    )
    # Show the native 512 × 231 rectangle of the previous reader, before resizing.
    patch = camera(path)[307:538, 384:896]
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(patch, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 87]
    )
    check(ok, "Image failed")
    h = o["hand"]
    shape = h["optical"]
    pos = shape["centre_mm"] if shape is not None else [None] * 3
    status = "gate declined" if not o["accepted"] else "measured" if shape else "pose unknown"
    return dict(
        x=pos[0],
        y=pos[1],
        z=pos[2],
        pitch=h["pitch"],
        gap=h["gap"],
        status=status,
        img=base64.b64encode(buffer).decode(),
    )


def render():
    rows, _, _ = measure.open_panel()
    observed = measure.read(rows)
    result = signed(results.FILE)["results"]
    check(
        result["observations"] == digest(measure.OBS) and result["verdict"] == "INCOMPLETE",
        "No sealed results",
    )
    data = dict(
        blocks=result["blocks"], hands=[image(o) for o in observed], thresholds=result["thresholds"]
    )
    count = result["census"]
    gaps = count["statuses"]["interrupted"]
    nominal = result["effects"]["z"]["nominal"]
    tile = [
        (str(112 - gaps) + " / 112", "Complete recordings"),
        (str(count["accepted"]), "Accepted handoffs"),
        (str(count["resolved"]), "Measurable poses"),
        (
            str(nominal["complete_contrasts"]) + " / 14",
            "Comparable height pairs across both setups",
        ),
    ]
    tiles = "".join(f"<b>{v}<span>{title}</span></b>" for v, title in tile)
    preds = result["predictions"]
    tests = [
        preds["primary"]["total"],
        *(preds["primary"]["mode"][k] for k in results.FAMILIES),
        preds["difference"],
    ]
    names = {
        "command": "Command only",
        "combined": "Scene and command",
        "coarse": "Four groups",
        "refined": "Within-group refinement",
    }
    column = "".join(
        f'<th>{label}<br>n = {t["n"]}</th>'
        for t, label in zip(tests, ["Overall", "Free", "Supported", "Paired shift"], strict=True)
    )
    body = ""
    for k, name in names.items():
        vals = [f'{t["scores"][k]:.5f}' if t["scores"] else "—" for t in tests]
        body += "<tr><td>" + name + "</td>" + "".join("<td>" + v + "</td>" for v in vals) + "</tr>"
    return (
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ReviseWAM · Pickup supports</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head>
<body><main><header>ReviseWAM &nbsp; / &nbsp; 2.2.6 &nbsp; / &nbsp; I-08 · Isaac Sim</header>
<h1>Do two small supports change the grip?</h1>
<p>The frozen robot picked up the tab and carried it to an original rack. Each grasp was assigned. Compare a free pickup with the same grasp on two level 2 mm supports.</p>
<aside>Incomplete panel · {gaps} interrupted. All comparisons are descriptive. Every motion stopped before placement. No seating verdict or autonomous repair was tested.</aside>
<div class="tiles">{tiles}</div>
<h2>Change in the measured grip</h2><p>Select a rack and measurement, then choose a grasp to view the wrist images. Each bar shows the difference between the two supported and two free attempts on that setup.</p>
<nav><label for="rack">Rack</label><select id="rack"><option>IO</option><option>OI</option></select>
<label for="field">Measurement</label><select id="field"><option value="z">Height Z (mm)</option><option value="x">Lengthwise X (mm)</option>
<option value="y">Lateral Y (mm)</option><option value="pitch">Long-axis elevation (°)</option><option value="gap">Jaw gap (mm)</option></select></nav>
<section><table class="chart"><thead><tr><th>Offset / height (mm)</th><th>Setup 1</th><th>Setup 2</th><th>Both setups</th></tr></thead><tbody id="cells"></tbody></table>
<p id="info" class="sub"></p></section>
<nav><strong id="choice"></strong><select id="setup" aria-label="Setup"><option value="0">Setup 1</option><option value="1">Setup 2</option></select></nav>
<p id="subtitle"></p><div class="photos" id="photos"></div>
<p class="sub">Wrist images show the native crop at arrival. The separate geometric measurement also uses an oblique camera and checks its fit against the workspace view. Height is relative to the hand. Jaw gap comes from the encoders.</p>
<h2>Could the model predict the grip before moving?</h2>
<p>Lower mean squared error is better. Each model predicts all seven grasps from the starting observation. Only the executed branch with an exact target and accepted handoff contributes to the primary comparison.</p>
<section><table><thead><tr><th>Grip forecast</th>{column}</tr></thead><tbody>{body}</tbody></table></section>
<p class="sub">Paired shift measures error in the change between supported and free pickups. The command-only forecast predicts zero change by construction. Two setups are the independent units.</p>
<footer><a href="paired-grasps.mp4">Watch the recorded pickups</a> · <a href="README.md">Read the report</a> · <a href="results.json">Inspect all measurements</a></footer>
</main><script>const data="""
        + serial(data).decode()
        + ";"
        + SCRIPT
        + "</script></body></html>"
    ).encode()


if __name__ == "__main__":
    publish(HTML, render())
