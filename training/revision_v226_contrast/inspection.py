"""The replay site is generated from read-only, post-audit evidence."""

from . import registration as reg, observe, external, analysis, video
from training.revision_v226_camera.readout import signed
from training.revision_v22.contracts import check, load, digest, publish, serial


def payload():
    lines = load(video.TIMELINE)
    check(
        lines["sha"] == digest(video.VIDEO)
        and lines["grades"] == digest(external.FILE)
        and lines["observations"] == digest(observe.FILE),
        "Video detached",
    )
    task = signed(analysis.FILE)
    support = task["release"]
    records = signed(observe.FILE)["records"]
    audit = signed(external.FILE)
    check(audit["results"] == digest(analysis.FILE), "Scoring order")
    answers = []
    for i, (t, s) in enumerate(zip(records, audit["records"], strict=True)):
        check(t["slot"] == s["slot"], "Wrong receipt")
        h = t.get("hand")
        hand = h.get("optical") if h else None
        answers.append(
            dict(
                i=i + 1,
                exit=t["status"],
                request=t.get("events", {}).get("D", {}).get("value"),
                release=t["clear"],
                rgb=t["rgb"],
                seated=s["success"],
                scored=s["scored"],
                reason=s["reason"],
                height=hand["centre_mm"][2] if hand else None,
                final=t.get("final_gap_mm"),
            )
        )
    return dict(
        panel=reg.config()["panel_mm"],
        items=answers,
        fps=lines["fps"],
        clips=lines["segments"],
        match=support["alignment"],
        summary=support["total"],
        external=audit["total"],
        n=len(records),
        commands=task["diagnostic"]["choices"],
        errors={
            key: (
                task["diagnostic"][key]["total"]["arms"]["balanced"]
                if task["diagnostic"][key]["total"]["n"]
                else {}
            )
            for key in ("primary", "change")
        },
    )


def page():
    return HTML.replace("@@STUDY@@", serial(payload()).decode().replace("<", "\\u003c")).encode()


HTML = r"""<!doctype html>
<html lang="en"><head><title>ReviseWAM · The same rack, two pickups</title>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f4f6f5;--ink:#162f38;--muted:#4e686e;--line:#d3dfdf;--sea:#087065;--blue:#235083;--brown:#9e4425}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.47 system-ui, sans-serif}
main{max-width:1240px;padding:24px 28px 44px;margin:auto}
header,.row,.metrics{display:flex;gap:14px;align-items:center;flex-wrap:wrap;justify-content:space-between}
header{font-weight:700;padding:0 0 15px;border-bottom:1px solid var(--line)}
.eyebrow,th,small{font-size:11px;letter-spacing:1px;text-transform:uppercase;font-weight:680;color:var(--muted)}
.tag{color:#73511b;background:#f5e9d0;padding:6px 10px;border-radius:6px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(29px,4.6vw,44px);letter-spacing:-1.6px;margin:22px 0 4px;line-height:1.22}
h2{font-size:20px;letter-spacing:-.4px}
p{color:var(--muted);max-width:880px;margin-top:6px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:20px 0 14px}
.metrics div{background:white;border:1px solid var(--line);padding:15px 18px;border-radius:10px}
.metrics b{display:block;font-size:27px;font-weight:640;font-variant-numeric:tabular-nums}
section{background:white;border:1px solid var(--line);border-radius:10px;padding:20px;margin-bottom:15px}
.cols{display:grid;grid-template-columns:minmax(0,0.91fr) minmax(0,1.3fr);gap:15px;align-items:start}
.controls{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0}
button,select{background:white;font:inherit;font-size:14px;font-weight:620;color:var(--ink);border:1px solid var(--line);cursor:pointer;border-radius:6px;padding:7px 13px}
button[aria-pressed=true],button:hover{color:white;background:var(--ink);border-color:var(--ink)}
button:focus-visible,select:focus-visible{outline:2px solid var(--blue)}
.grid{display:grid;grid-template-columns:1.23fr 1fr 1fr;gap:6px;align-items:center;text-align:center}
.grid button{font-variant-numeric:tabular-nums;font-size:14px}
.grid small{padding:3px;letter-spacing:.4px}
.duo{display:flex;gap:5px;justify-content:center}
.duo span{display:inline-block;text-align:center;border-radius:5px;font-size:14px;font-weight:630;width:38px;padding:6px 0}
.yes{color:#006355;background:#d6eee7}
.no{color:#8c391d;background:#f9e6de}
.u{color:#555f62;background:#e7edef}
.note{font-size:13px;line-height:1.45;margin:10px 0 4px}
#match{margin-top:11px;border-top:1px solid var(--line);padding-top:10px}
video{width:100%;display:block;background:#132f37;aspect-ratio:1240/900;border-radius:6px;margin:12px 0}
a{color:#215983;text-underline-offset:3px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;margin-top:10px;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:8px 10px;border-bottom:1px solid #e1e9e7}
td:first-child,th:first-child{text-align:left;padding-left:0}
tr:last-child td{border:none}
td b{color:var(--sea)}
#anchor{font-size:14px;color:var(--blue)}
@media(max-width:1000px){.cols{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr 1fr 1fr}}
@media(max-width:620px){main{padding:16px 12px}section{padding:14px}.metrics{gap:8px}.metrics div{padding:10px}.metrics b{font-size:23px}button,select{font-size:13px;padding:7px}.duo span{width:28px}td,th{padding:7px}}
</style></head>
<body><main>
<header><span>ReviseWAM &nbsp; / &nbsp; 2.2.6</span><span class="eyebrow">I-10 &nbsp; · &nbsp; 16 December 2026</span><span class="tag eyebrow">Frozen skill diagnostic</span></header>
<h1>Same rack, two pickup conditions</h1>
<p>The experiment assigned seven grasps. Frozen learned policies executed each one twice from a free pickup and twice from two low supports. Select a command to watch the four trials together.</p>
<div class="metrics" id="metrics"></div>
<div class="cols">
<section>
<h2>Choose an observation</h2>
<div class="controls"><select id="setup" aria-label="Starting setup"><option value="0">Setup 1</option><option value="1">Setup 2</option></select><select id="rack" aria-label="Rack"><option>IO</option><option>OI</option></select></div>
<div class="controls"><button id="sensor" aria-pressed="true">Clear withdrawal</button><button id="audit" aria-pressed="false">Independent seating</button></div>
<div class="grid" id="grid"></div>
<p class="note">The command is offset / height in millimetres. Each cell shows takes 1 and 2. A dash indicates an unresolved observation.</p>
<p class="note" id="meaning"></p>
<p class="note" id="match"></p>
</section>
<section>
<div class="row"><h2 id="selection"></h2><button id="play">Replay group</button></div>
<video id="movie" controls playsinline preload="metadata" src="paired-replay.mp4"></video>
<p class="note" id="anchor"></p>
<p class="note">The replay uses logged camera observations at 3× simulation speed. The last available image is held when a trial ends. Use the video controls to adjust speed or enter full screen.</p>
</section></div>
<section><h2>What happened in these four attempts?</h2>
<div class="scroll" id="details"></div><p class="note">Grip Z is the hand-relative optical estimate at arrival. A dash marks a missing estimate. “Open request” records whether the policy asked the fingers to open. The raw reviewer receives RGB only. The independent simulator score is revealed after the sensor result is locked. A stopped execution receives no completion credit.</p>
</section>
<section><h2>Did forecasting change the ranking?</h2>
<p>These forecasts used the initial camera views and all seven commands, before the grip measurements were read. The frozen scorer estimates release and the displayed rankings were never dispatched.</p>
<div class="scroll" id="models"></div>
<p class="note">Grip errors are mean squared differences in the frozen reader’s coordinates. A smaller number is better. The rightmost column counts disagreements with the neural command-only baseline on the same starts.</p></section>
<p class="note"><a href="README.md">Read the analysis</a> &nbsp; · &nbsp; <a href="paired-replay.mp4">Full video</a> &nbsp; · &nbsp; <a href="sensor-results.json">Sensor results</a> &nbsp; · &nbsp; <a href="external-scores.json">External audit</a> &nbsp; · &nbsp; <a href="manifest.json">Evidence record</a></p>
</main>
<script>
const d=@@STUDY@@,$=id=>document.getElementById(id),film=$('movie');
let goal=0,mode='release',current=null,playingGroup=false;
const text=(x,y='Yes',n='No')=>x===null?'—':x?y:n;
const mark=v=>'<span class="'+(v===null?'u':v?'yes':'no')+'">'+text(v,'✓','×')+'</span>';
const label=g=>(g[0]>0?'+':'')+g[0]+' / '+g[1];
const table=(h,r)=>'<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+r.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
$('metrics').innerHTML=[['Attempts',d.n],['Clear withdrawals',d.summary.clear],['Independent seats',d.external.seats],['Clear but missed',d.external.clear_without_seat.length]].map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('');
const titles={C:'Command only',mean:'Mean grip per command',G:'Overall projection',P:'Paired projection',Z:'RGB height + command',diff_Z:'Height difference model'};
const number=n=>n==null?'—':n.toFixed(5);
$('models').innerHTML=table(['Frozen predictor','Arrival error','Change error','Rank changes vs command'],Object.keys(titles).map(n=>[titles[n],number(d.errors.primary[n]),number(d.errors.change[n]),d.commands[n].vs_C+' / '+d.commands[n].n]));
function select(i,seek=true){
  goal=i; const rack=$('rack').value,p=+$('setup').value;
  const group=d.clips.filter(k=>k.parent===p&&k.rack===rack);
  const match=d.match.find(k=>k.parent===p&&k.rack===rack);
  current=group[i]; const ex=current.indices.map(n=>d.items[n]);
  let grid='<small>Command</small><small>Free</small><small>Supported</small>';
  group.forEach((v,j)=>{
   let a=v.indices.map(n=>d.items[n][mode]);
   grid+='<button data-goal="'+j+'" aria-pressed="'+(j===i)+'">'+label(v.goal)+'</button><div class="duo">'+mark(a[0])+mark(a[2])+'</div><div class="duo">'+mark(a[1])+mark(a[3])+'</div>';
  });
  $('grid').innerHTML=grid;
  $('grid').querySelectorAll('button').forEach(b=>b.onclick=()=>select(+b.dataset.goal));
  $('sensor').setAttribute('aria-pressed',mode==='release');
  $('audit').setAttribute('aria-pressed',mode==='seated');
  $('meaning').textContent=mode==='release'?'A check indicates confirmed opening and clear withdrawal. Seating is assessed separately.':'A check indicates a terminal seat by independent scoring. This evidence is for evaluation only.';
  $('match').textContent=match.eligible?'All 28 starts passed the pre-motion match.':'This setup failed the pre-motion match. Its attempts remain in the totals.';
  $('selection').textContent=rack+' · Setup '+(p+1)+' · '+label(current.goal)+' mm';
  $('anchor').textContent='Attempts '+ex.map(v=>'#'+v.i).join('   /   ')+'   ·   Free at left, supported at right';
  $('details').innerHTML=table(['Attempt','Condition','Take','Grip Z (mm)','Open request','Clear','RGB call','External result'],ex.map((v,j)=>[
    '#'+v.i,j%2?'Supported':'Free',1+Math.floor(j/2),v.height===null?'—':v.height.toFixed(2),text(v.request),text(v.release),
    v.scored?({u:'Unknown',s:'Seat',m:'Miss'})[v.rgb]:'No call',v.scored?v.reason.replaceAll('_',' '):v.seated===null?'Unknown':'Stopped'
  ]));
  playingGroup=false;
  if(seek){film.pause();if(film.readyState) film.currentTime=current.start/d.fps;}
}
film.onloadedmetadata=()=>{if(current)film.currentTime=current.start/d.fps};
film.ontimeupdate=()=>{
 if(!current||film.readyState<1)return;
 const k=Math.floor(film.currentTime*d.fps+.001);
 if(playingGroup&&k>=current.start+current.frames-1){
    playingGroup=false;film.pause();film.currentTime=(current.start+current.frames-2)/d.fps;return;
 }
 const clip=d.clips.find(c=>k>=c.start&&k<c.start+c.frames);
 if(clip&&clip!==current){
   $('setup').value=String(clip.parent);$('rack').value=clip.rack;
   select(d.panel.findIndex(g=>label(g)===label(clip.goal)),false);
 }
};
$('play').onclick=()=>{film.currentTime=current.start/d.fps;playingGroup=true;film.play()};
$('setup').onchange=$('rack').onchange=()=>select(goal);
$('sensor').onclick=()=>{mode='release';select(goal)};
$('audit').onclick=()=>{mode='seated';select(goal)};
select(0);
</script></body></html>"""


if __name__ == "__main__":
    publish(reg.REPORT / "inspect.html", page())
