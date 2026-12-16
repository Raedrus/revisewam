"""Offline HTML readout from signed end-of-study measurements only."""

from handoff import check_v226_redesign as audit
import json

TARGET = audit.REPORT / "inspect.html"


def payload():
    def item(title):
        return audit.signed(audit.at(title))

    x = item("results")["results"]
    r = item("repeatability")
    m = item("motors")

    def slim(data):
        keep = lambda t: {k: t[k] for k in ("n", "parents", "arms")}
        out = {"total": {"all": keep(data["total"])}}
        for group in ("ordinal", "goal", "mode", "layout"):
            if group in data:
                out[group] = {k: keep(t) for k, t in data[group].items()}
        return out

    return dict(
        primary=slim(x["primary"]),
        paired=slim(x["paired"]),
        training=x["train_counts"],
        menu=item("shadow")["rates"],
        cross=r["summary"],
        n=r["n"],
        arms=x["names"],
        counts=m["counts"],
    )


def page(data):
    raw = json.dumps(
        data, separators=(",", ":"), sort_keys=True, ensure_ascii=True, allow_nan=False
    )
    return HTML.replace("@@DATA@@", raw.replace("<", "\\u003c"))


def render(replay=False):
    audit.inspect()
    value = page(payload()).encode()
    if not replay:
        with TARGET.open("xb") as f:
            f.write(value)
    audit.check(TARGET.read_bytes() == value, "Different inspection page")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Grip forecasts · ReviseWAM I-09</title>
<style>
:root{--ink:#172f39;--muted:#526875;--f:#526c9b;--b:#037a76;--red:#a4482a;--line:#d4dedc;--soft:#f2f6f6}
*{box-sizing:border-box}
body{font:15px/1.5 Inter,system-ui,sans-serif;color:var(--ink);background:#f7f9f8;margin:0}
main{max-width:1120px;margin:0 auto;padding:30px 28px 60px}
header,nav,.flex{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}
header{border-bottom:1px solid var(--line);padding-bottom:16px}
.brand{font-weight:750;letter-spacing:-.4px;font-size:17px}
.eyebrow,th,.tag{font-size:11px;font-weight:700;letter-spacing:1.15px;text-transform:uppercase}
.tag{color:#765623;background:#f7efd9;padding:6px 11px;border-radius:5px}
h1,h2,h3,p{margin:0} h1{font-size:clamp(31px,4.5vw,46px);letter-spacing:-1.9px;line-height:1.08;margin:28px 0 12px}
h2{font-size:21px;letter-spacing:-.5px} h3{font-size:16px;line-height:1.4}
p{color:var(--muted)}.intro{max-width:860px;font-size:16px}
nav{margin:24px 0 12px}button,select{font:inherit;font-size:14px;font-weight:600;background:white;color:var(--ink);cursor:pointer;padding:10px 15px;border:1px solid var(--line);border-radius:6px}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
select{max-width:100%}label{font-size:13px;color:var(--muted);display:flex;align-items:center;gap:10px}
section{background:white;border-radius:11px;border:1px solid var(--line);padding:22px 24px 20px;margin-bottom:14px}
.note{font-size:13px;color:var(--muted);margin-top:8px}
#scope{font-weight:600;font-size:13px;color:#4d6065}
.columns{display:grid;grid-template-columns:1.11fr 1fr;gap:24px;margin-top:17px}
.board{display:grid;grid-template-columns:112px 1fr 1fr;gap:9px;align-items:center}
.board span{font-size:14px;font-weight:600}.board .cap{font-size:12px;color:var(--muted)}
.cell{padding:14px 15px;border-radius:7px;line-height:1.4;background:var(--soft);font:600 23px/1.4 ui-monospace,monospace;font-variant-numeric:tabular-nums}
.free{color:var(--f)}.balanced{color:var(--b)}
.track{height:6px;margin-top:8px;background:#e0e6eb;border-radius:1px}
i{display:block;height:100%;background:currentColor;border-radius:1px}
aside{padding:14px 18px;background:#f9fafb;border-radius:7px}
.effect{display:flex;justify-content:space-between;align-items:baseline;gap:4px;padding:7px 0;font-size:14px;border-bottom:1px solid var(--line)}
.effect:last-of-type{border-bottom:0}
.pos{color:var(--b)} .neg{color:var(--red)}
b,td{font-variant-numeric:tabular-nums}
aside b{font:600 15px ui-monospace,monospace}
table{width:100%;border-collapse:collapse;font-size:14px;margin-top:6px;white-space:nowrap}
td,th{padding:7px 9px;text-align:right;border-bottom:1px solid #e5ebe9}th{color:var(--muted)}
td:first-child,th:first-child{text-align:left}
tr:last-child td{border-bottom:none}
tr.hi{background:#f1f6f7;font-weight:600}
td small{color:var(--muted);margin-left:10px;font-weight:400}
details{margin-top:12px}summary{font-weight:650;cursor:pointer;color:#245573}
a{color:#165775;text-underline-offset:3px}
.scroll{overflow-x:auto}.footer{padding:6px;font-size:13px}
@media(max-width:820px){main{padding:15px}section{padding:16px}.columns{grid-template-columns:1fr;gap:15px}.cell{font-size:18px;padding:10px}.board{grid-template-columns:90px 1fr 1fr;gap:7px}.board span{font-size:12px}nav .flex{gap:4px}button{font-size:13px;padding:9px 10px}td,th{padding:6px}}
@media(max-width:430px){.cell{font-size:15px;padding:8px 5px}.board{grid-template-columns:78px 1fr 1fr}.board .cap{font-size:11px}}
</style></head>
<body><main>
<header><div class="brand">ReviseWAM <span style="color:#637686">/ 2.2.6</span></div><div class="eyebrow">I-09 &nbsp;·&nbsp; 16 Dec 2026</div><div class="tag">Development only</div></header>
<h1>What improves the grip forecast?</h1>
<p class="intro">The robot practised the same seven grasp commands with frozen skills. One training set used free pickups alone. The other replaced half with pickups from two low supports. Both image projections reduce the same DINOv2 features to four numbers.</p>
<nav><div class="flex"><button id="hand" aria-pressed="true">Arrival grip</button><button id="change" aria-pressed="false">Change in grip</button></div>
<label>Show <select id="subset" aria-label="Evaluation subset"></select></label></nav>
<section aria-live="polite">
<div class="flex"><h2 id="metric"></h2><div id="scope"></div></div>
<p class="note" id="meaning"></p>
<div class="columns" id="panel">
<div><div class="board" id="board"></div>
<p class="note">Each bar starts at zero. Shorter means lower error. The features at left preserve overall variation. Those at right preserve differences between matched practice images.</p></div>
<aside><h3>Reduction in error</h3><div id="changes"></div><p class="note">Positive values indicate improvement. Interaction measures how much the visual gain changes with balanced practice.</p></aside></div>
</section>
<section><h2>Checks against simpler forecasts</h2>
<p class="note">The same evaluation subset applies here. Each column uses its own training sample. The height difference model is a secondary control that predicts the change from camera-estimated height and the command. The frozen historical models have identical entries across columns.</p>
<div id="mainTable" class="scroll"></div>
<details><summary>All auxiliary models and unchanged predecessors</summary><div class="scroll" id="auxTable"></div>
<p class="note">Swap exchanges non-command evidence during training. Difference models learn the within-command change directly. Z is the pickup height estimated from the camera before motion.</p></details>
</section>
<section><div class="flex"><h2>Does the image cue repeat across racks?</h2><span class="eyebrow" id="coverage"></span></div>
<p class="note">This check always uses the full matched sample. A positive dot product means the change from free to supported points in a similar direction on IO and OI. Median agreement ranges from −1 to 1.</p>
<div id="repeat" class="scroll"></div><p class="note">The last column scores each predicted grip change against the change measured on the opposite rack. Image features have no grip error of their own.</p></section>
<section><h2>Can the forecast change a grasp ranking?</h2>
<p class="note">With the rack image held fixed, replace the grip forecasts with those from the other pickup condition. The frozen release scorer ranks seven actions. Each complete pair is counted in both directions. These are offline switches, with no placement scores.</p>
<div id="choices" class="scroll"></div></section>
<p class="footer" id="footer"></p>
<p class="footer"><a href="README.md">Study report</a> &nbsp;·&nbsp; <a href="results.json">Signed metrics</a> &nbsp;·&nbsp; <a href="repeatability.json">Rack check</a> &nbsp;·&nbsp; <a href="shadow.json">Rankings</a> &nbsp;·&nbsp; <a href="manifest.json">Manifest</a></p>
</main><script>
const D=@@DATA@@, $=id=>document.getElementById(id), f=n=>n==null?'—':n.toFixed(5);
const signed=n=>'<b class="'+(n>0?'pos':n<0?'neg':'')+'">'+(n>0?'+':'')+f(n)+'</b>';
const labels={C:'Command only',G:'Overall projection',P:'Paired projection',diff_Z:'Height difference model',GZ:'Overall + RGB height',PZ:'Paired + RGB height',Z:'RGB height + command',mean:'Mean grip per command',swap_P:'Swap paired evidence',swap_PZ:'Swap paired + height',old_command:'Frozen command',old_combined:'Frozen continuous',old_coarse:'Frozen four groups',old_refined:'Frozen refinement'};
function label(k){return labels[k]||'Difference · '+labels[k.slice(5)]}
function table(headers,rows){return '<table><thead><tr>'+headers.map(q=>'<th>'+q+'</th>').join('')+'</tr></thead><tbody>'+rows.map(a=>'<tr'+(a[0]?' class="hi"':'')+'>'+a.slice(1).map(q=>'<td>'+q+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const main=['C','mean','G','P','GZ','PZ','Z','diff_Z','old_combined'], diets=['free','balanced'];
let mode='primary';
function load(modeName){
 let s=$('subset'), was=s.value;
 mode=modeName;
 $('hand').setAttribute('aria-pressed',mode=='primary');
 $('change').setAttribute('aria-pressed',mode=='paired');
 s.replaceChildren();
 for(const [key,title] of Object.entries({total:'All test setups',mode:'Pickup',layout:'Rack',ordinal:'Setup',goal:'Command'})){
   if(!D[mode][key]) continue;
   let group=document.createElement('optgroup');
   group.label=title;
   for(let k of Object.keys(D[mode][key])){
     let caption={free:'Free',flat2:'Supported'}[k]||k;
     if(key=='ordinal') caption=1+(+k)-4;
     if(key=='goal') caption=JSON.parse(k).join(' / ')+' mm';
     group.appendChild(new Option(key=='total'?title:title+' · '+caption,key+'|'+k));
   }
   s.appendChild(group);
 }
 if([...s.options].some(e=>e.value==was))s.value=was;
 show();
}
function show(){
 let [group,key]=$('subset').value.split('|'), r=D[mode][group][key], p=mode=='paired';
 $('metric').textContent=p?'Error in the supported-minus-free change':'Error in the predicted arrival grip';
 $('scope').textContent=r.n+(p?' matched pairs':' pickups')+' · '+r.parents+' setup'+(r.parents==1?'':'s');
 $('meaning').textContent=p?'Command-only predicts zero change. The comparison holds the command, setup and rack fixed.':'Mean squared error in four learned grip coordinates, averaged across independent setups. The units are squared latent coordinates.';
 $('panel').style.display=r.n?'grid':'none';
 if(!r.n){$('mainTable').textContent='No supported comparisons';$('auxTable').textContent='';return}
 const a=r.arms.free,b=r.arms.balanced,z=Math.max(a.G,a.P,b.G,b.P,1e-14);
 const cell=(t,x)=>'<div class="cell '+t+'">'+f(x)+'<div class="track"><i style="width:'+x/z*100+'%"></i></div></div>';
 $('board').innerHTML='<span class="cap">Practice</span><span>Overall · G</span><span>Paired · P</span><span class="free">Free only</span>'+cell('free',a.G)+cell('free',a.P)+'<span class="balanced">Balanced</span>'+cell('balanced',b.G)+cell('balanced',b.P);
 $('changes').innerHTML=[['New features, free only',a.G-a.P],['New features, balanced',b.G-b.P],['Balance with overall features',a.G-b.G],['Balance with paired features',a.P-b.P],['Interaction',(b.G-b.P)-(a.G-a.P)]].map(([k,v])=>'<div class="effect"><span>'+k+'</span>'+signed(v)+'</div>').join('');
 let scores=names=>table(['Forecast','Free only','Balanced','Balance gain'],names.map(k=>[k=='G'||k=='P',label(k),f(a[k]),f(b[k]),signed(a[k]-b[k])]));
 $('mainTable').innerHTML=scores(main);
 $('auxTable').innerHTML=scores(D.arms.filter(k=>!main.includes(k)));
}
$('hand').onclick=()=>load('primary');$('change').onclick=()=>load('paired');$('subset').onchange=show;
load('primary');
$('coverage').textContent=D.n+' of 28 setup–command groups';
let repeatNames={dino:'DINOv2 before projection',free_G:'Overall · free only',free_P:'Paired · free only',balanced_G:'Overall · balanced',balanced_P:'Paired · balanced',rgb_height:'RGB height',observed:'Observed grip','balanced/C':'Command forecast · balanced','balanced/G':'Overall forecast · balanced','balanced/P':'Paired forecast · balanced','balanced/PZ':'Paired + height · balanced','balanced/diff_Z':'Height difference · balanced'};
$('repeat').innerHTML=D.n?table(['Measurement','Positive','Median','Opposite rack error'],Object.entries(repeatNames).map(([k,n])=>{
 let m=D.cross[k];return [k=='observed',n,m.positive+' / '+D.n,m.median.toFixed(3),f(m.error)];
})):'No complete cross-rack comparisons.';
$('choices').innerHTML=table(['Forecast','Switches · free only','Switches · balanced'],main.map(k=>[k=='P'||k=='G',label(k),...diets.map(d=>{let a=D.menu[d][k];return a.held_station+' / '+a.held_station_n})]));
$('footer').textContent='Each training set used '+D.training.free+' examples. The frozen skills applied '+(D.counts.grasp+D.counts.carry).toLocaleString('en-US')+' motor commands across practice and evaluation. All grasps were assigned and each run stopped before PLACE.';
</script></body></html>"""


if __name__ == "__main__":
    render()
