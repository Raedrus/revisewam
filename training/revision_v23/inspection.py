"""The replay site is generated from read-only, post-audit evidence."""

from . import (
    registration as reg,
    observe,
    external,
    analysis,
    video,
    contrast,
    views,
    optics,
    handoff_audit,
    pitch_check,
)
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
    lens = signed(optics.FILE)
    wrist = signed(handoff_audit.FILE)
    pitch = signed(pitch_check.FILE)
    check(
        pitch["source"] == digest(optics.FILE)
        and lens["handoff"] == digest(handoff_audit.FILE)
        and wrist["decision"] == digest(analysis.FILE),
        "Different diagnostic evidence",
    )
    answers = []
    for i, (t, s) in enumerate(zip(records, audit["records"], strict=True)):
        check(t["slot"] == s["slot"], "Wrong receipt")
        z = wrist["records"][i]
        pose = lens["records"][i]
        check(z["slot"] == t["slot"] == pose["slot"], "Different handoff")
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
                longitudinal=hand["centre_mm"][0] if hand else None,
                final=t.get("final_gap_mm"),
                failures=[k for k, v in s.get("checks", {}).items() if not v],
                fit=z["fit"],
                span=z.get("details", {}).get("inferred_vertical_mm"),
                pitch=h["pitch"] if h else None,
                alignment=pose["estimate"]["sensitive"] if pose["estimate"] else None,
                arrival_gap=z.get("arrival_gap_mm"),
            )
        )
    measures = {"primary": task["diagnostic"]["primary"]}
    for name, z in task["diagnostic"]["changes"].items():
        measures[name] = z["change"]

    def compact(m):
        return dict(
            n=m["n"],
            best=m["hindsight"],
            tables={k: [v["known"], v["potential"]] for k, v in m["tables"].items()},
            reversals={
                k: [len(v["reversals"]), len(v["witnessed"])] for k, v in m["contrasts"].items()
            },
        )

    check(
        len(lines["segments"]) == 28
        and sorted(i for k in lines["segments"] for i in k["indices"]) == list(range(168)),
        "Missing chapter",
    )
    rows = load(reg.REG)["rows"]
    for s in lines["segments"]:
        check(
            [contrast.cellkey(rows[i]) for i in s["indices"]]
            == [
                (s["parent"], s["rack"], f, tuple(s["goal"]), r)
                for r in range(2)
                for f in contrast.FEEDS
            ],
            "Unexpected replay order",
        )
    return dict(
        comparison=dict(sensor=compact(support["full"]), score=compact(audit["full"])),
        requirements=support["gates"],
        feeds=[
            [name, support["by"]["mode"][key], audit["by"]["mode"][key]["seats"]]
            for key, name in (("open", "Open"), ("g16", "16 mm"), ("g4", "4 mm"))
        ],
        projection=pitch["unresolved"],
        counts={key: v["total"]["n"] for key, v in measures.items()},
        photos=load(views.INDEX)["rows"],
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
            key: (v["total"]["arms"]["balanced"] if v["total"]["n"] else {})
            for key, v in measures.items()
        },
    )


def page():
    return HTML.replace("@@STUDY@@", serial(payload()).decode().replace("<", "\\u003c")).encode()


HTML = r"""<!doctype html>
<html lang="en"><head><title>ReviseWAM · One carrier, three feeder settings</title>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f4f6f5;--ink:#162f38;--muted:#4e686e;--line:#d3dfdf;--sea:#087065;--blue:#235083;--brown:#9e4425}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.47 system-ui, sans-serif}
main{max-width:1360px;padding:24px 28px 44px;margin:auto}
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
.grid{display:grid;grid-template-columns:minmax(76px,1.15fr) repeat(3,1fr);gap:6px;align-items:center;text-align:center}
.grid button{padding:8px 3px;font-variant-numeric:tabular-nums;font-size:14px}
.grid small{padding:2px 0;letter-spacing:.4px}
.duo{display:flex;gap:5px;justify-content:center}
.duo span{display:inline-block;text-align:center;border-radius:5px;font-size:14px;font-weight:630;width:33px;padding:6px 0}
.yes{color:#006355;background:#d6eee7}
.no{color:#8c391d;background:#f9e6de}
.u{color:#555f62;background:#e7edef}
.note{font-size:13px;line-height:1.45;margin:10px 0 4px}
#match{margin-top:11px;border-top:1px solid var(--line);padding-top:10px}
video{width:100%;display:block;background:#132f37;aspect-ratio:1600/900;border-radius:6px;margin:12px 0}
a{color:#215983;text-underline-offset:3px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;margin-top:10px;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:8px 10px;border-bottom:1px solid #e1e9e7}
td:first-child,th:first-child{text-align:left;padding-left:0}
tr:last-child td{border:none}
td b{color:var(--sea)}
#anchor{font-size:14px;color:var(--blue)}
@media(max-width:1000px){.cols{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr 1fr 1fr 1fr}}
@media(max-width:620px){main{padding:16px 12px}section{padding:14px}.metrics{gap:8px}.metrics div{padding:10px}.metrics b{font-size:23px}button,select{font-size:13px;padding:7px}.duo span{width:24px}td,th{padding:7px}}
#gallery{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr));margin-top:12px}
#gallery h3{font-size:16px;margin:0 0 8px}
#gallery img{width:100%;display:block;height:auto;border-radius:6px}
#gallery a{display:block;margin-top:8px}#gallery small{letter-spacing:.4px}
.unseen{aspect-ratio:4/3;display:grid;place-items:center;background:var(--bg);color:var(--muted);border-radius:6px}
@media(max-width:660px){#gallery{grid-template-columns:1fr}}
</style></head>
<body><main>
<header><span>ReviseWAM &nbsp; / &nbsp; 2.3</span><span class="eyebrow">C0 &nbsp; · &nbsp; 16 December 2026</span><span class="tag eyebrow">Frozen skill diagnostic</span></header>
<h1>Same carrier, three feeder settings</h1>
<p>Two starting poses, two carrier openings and three pickup conditions. The experiment assigned all seven grasps to frozen learned skills. Select a command to compare both takes at all three feeder settings.</p>
<div class="metrics" id="metrics"></div>
<div class="cols">
<section>
<h2>Choose an observation</h2>
<div class="controls"><select id="setup" aria-label="Starting setup"><option value="0">Setup 1</option><option value="1">Setup 2</option></select><select id="rack" aria-label="Carrier opening"><option value="west">West opening</option><option value="east">East opening</option></select></div>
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
<section><h2>What happened in these six attempts?</h2>
<div class="scroll" id="details"></div><p class="note">Grip X estimates the tab’s longitudinal position in the hand from arrival images, including the extra audit view. A dash marks a missing estimate. “Open request” records whether the policy asked the fingers to open. The raw reviewer receives RGB only. The independent simulator score is revealed after the sensor result is locked. A stopped execution receives no completion credit.</p>
</section>
<section><h2>Why did the handoff stop?</h2>
<p>The wrist check assumes a horizontal tab and accepts an inferred height between −20 and +10 mm relative to the gripper. Compare the six trials above. The last column uses extra cameras for diagnosis only. It checks a 10 mm arrival tolerance and joint limits. It cannot certify a seat.</p>
<div class="scroll" id="handoff"></div>
<p class="note" id="project"></p></section>
<section><div class="row"><h2 id="viewtitle">Camera reference</h2>
<select aria-label="Camera phase" id="phase"><option value="start-workspace.png">Start · workspace</option><option value="arrival-wrist.png">Arrival · wrist</option><option value="settled-workspace.png">Settled · workspace</option></select></div>
<p>These full camera frames always show the first take at 0 / 13 mm for the selected setup and carrier. This keeps the reference grasp constant while you browse the other commands above. Open a frame to inspect the original pixels.</p>
<div id="gallery"></div></section>
<section><h2>Where did trials stop?</h2><div class="scroll" id="funnel"></div>
<p class="note">All 168 attempts count. The host assigned the grasp each time. The 54 unknown handoffs stopped before PLACE. The live reviewer remained unqualified. Only the final column uses the independent outcome.</p></section>
<section><h2>Could a simple rule explain the result?</h2>
<p>Each of the 12 menus has seven candidate grasps. A confirmed win requires two successful takes. Hindsight can choose separately in every menu. A rule must reuse the same choice wherever its inputs match.</p>
<div class="scroll" id="rules"></div>
<p class="note">Each entry shows confirmed wins and, in parentheses, the maximum including unresolved cases. A rule has access to the design labels here only for comparison. Neither the learned policies nor the forecaster received them.</p>
<h2 style="margin-top:20px">Did the winning grasp reverse?</h2>
<div class="scroll" id="reversals"></div>
<p class="note">A reversal requires the same two commands to exchange wins and losses on the same carrier across both setups, with both takes agreeing. The grip check also requires accepted arrivals and at least 1 mm of consistent optical separation after allowing for measurement sensitivity. Open versus 16 mm is the registered primary test.</p>
<p class="note" id="gates"></p>
</section>
<section><h2>Did forecasting change the ranking?</h2>
<p>These forecasts used the initial camera views and all seven commands, before the grip measurements were read. The frozen scorer estimates release and the displayed rankings were never dispatched.</p>
<div class="scroll" id="models"></div>
<p class="note">Grip errors are mean squared differences in the frozen reader’s coordinates. A smaller number is better. The change columns compare predicted and measured grip differences within paired starts. The final column counts first-choice disagreements with the neural command-only baseline. The archived release scorer is unqualified on this carrier. Its recommendations have no execution credit.</p></section>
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
const short=v=>v==null?'—':v.toFixed(2);
$('funnel').innerHTML=table(['Feeder','Assigned','Lifted','Unknown handoff','Accepted','Opened','Clear','Seated'],d.feeds.map(([name,v,k])=>[name,v.n,v.lift,v.unknown,v.arrived,v.opening,v.clear,k]));
const pc=d.projection;
$('project').textContent='Post hoc check across all setups. Of '+pc.assigned+' unknown handoffs, '+pc.n+' had a measurable camera pose. Projecting a box at the observed tilt reproduced '+pc.measured_pitch.below+' below-range readings. Flattening the same pose reproduced '+pc.flat.below+'. These comparisons share the wrist image and do not change any outcome.';
const ht=d.comparison.sensor,pt=d.comparison.score;
const rules={constant:'One command',rack:'Carrier only',preparation:'Feeder only',presence:'Carrier × fence present',both:'Carrier × exact feeder'};
const record=(z,k)=>z.tables[k][0]+' ('+z.tables[k][1]+')';
$('rules').innerHTML=table(['Choice rule','Clear withdrawal / 12','Independent seating / 12'],[...Object.entries(rules).map(([k,name])=>[name,record(ht,k),record(pt,k)]),['<b>Confirmed hindsight</b>',ht.best,pt.best]]);
const contrasts={open_g16:'Open vs 16 mm', open_g4:'Open vs 4 mm', g16_g4:'16 vs 4 mm'};
$('reversals').innerHTML=table(['Change','Clear reversals','With grip check','Seat reversals','With grip check'],Object.entries(contrasts).map(([k,name])=>[name,...ht.reversals[k],...pt.reversals[k]]));
const tests={known:'known outcomes',matched:'pre-motion matching',primary_hold_reversal:'primary grip reversal',beyond_carrier:'15-point gain over carrier only',beyond_table:'gain over carrier × exact feeder'};
$('gates').textContent='Registered sensor checks  ·  '+Object.entries(tests).map(([k,n])=>n+' '+(d.requirements[k]?'✓':'×')).join('   /   ');
const number=n=>n==null?'—':n.toFixed(5);
const fields=['primary',...Object.keys(contrasts)];
$('models').innerHTML=table(['Frozen predictor',...fields.map(k=>(contrasts[k]||'Arrival')+' ('+d.counts[k]+')'),'Choice changes vs command'],Object.keys(d.commands).map(n=>[titles[n]||n,...fields.map(k=>number(d.errors[k][n])),d.commands[n].vs_C+' / '+d.commands[n].n]));
function cameras(){
 const rack=$('rack').value,p=+$('setup').value,phase=$('phase').value;
 const cols=d.photos.filter(v=>v.parent===p&&v.rack===rack);
 $('viewtitle').textContent='Camera reference · '+rack+' · Setup '+(p+1);
 $('gallery').innerHTML=cols.map(v=>{
  const name=({open:'Open',g16:'16 mm gap',g4:'4 mm gap'})[v.mode]+'  ·  #'+(v.index+1);
  const file=v.photos[phase];
  return '<div><h3>'+name+'</h3>'+(file?'<a target="_blank" rel="noopener" href="'+file+'"><img alt="'+name+' '+phase+'" src="'+file+'"></a>':'<div class="unseen">No recorded frame</div>')+'</div>';
 }).join('');
}
$('phase').onchange=cameras;
function select(i,seek=true){
  cameras();
  goal=i; const rack=$('rack').value,p=+$('setup').value;
  const group=d.clips.filter(k=>k.parent===p&&k.rack===rack);
  const match=d.match.find(k=>k.parent===p&&k.rack===rack);
  current=group[i]; const ex=current.indices.map(n=>d.items[n]);
  let grid='<small>Command</small><small>Open</small><small>16 mm</small><small>4 mm</small>';
  group.forEach((v,j)=>{
   let a=v.indices.map(n=>d.items[n][mode]);
   grid+='<button data-goal="'+j+'" aria-pressed="'+(j===i)+'">'+label(v.goal)+'</button><div class="duo">'+mark(a[0])+mark(a[3])+'</div><div class="duo">'+mark(a[1])+mark(a[4])+'</div><div class="duo">'+mark(a[2])+mark(a[5])+'</div>';
  });
  $('grid').innerHTML=grid;
  $('grid').querySelectorAll('button').forEach(b=>b.onclick=()=>select(+b.dataset.goal));
  $('sensor').setAttribute('aria-pressed',mode==='release');
  $('audit').setAttribute('aria-pressed',mode==='seated');
  $('meaning').textContent=mode==='release'?'A check indicates confirmed opening and clear withdrawal. Seating is assessed separately.':'A check indicates a terminal seat by independent scoring. This evidence is for evaluation only.';
  $('match').textContent=match.eligible?'All 42 starts passed the pre-motion match.':'This setup failed the pre-motion match. Its attempts remain in the totals.';
  $('selection').textContent=rack[0].toUpperCase()+rack.slice(1)+' · Setup '+(p+1)+' · '+label(current.goal)+' mm';
  $('anchor').textContent='Attempts '+ex.map(v=>'#'+v.i).join('   /   ')+'   ·   Open, 16 mm, 4 mm from left to right';
  $('details').innerHTML=table(['Attempt','Condition','Take','Grip X (mm)','Open request','Clear','RGB call','External result'],ex.map((v,j)=>[
    '#'+v.i,['Open','16 mm','4 mm'][j%3],1+Math.floor(j/3),v.longitudinal===null?'—':v.longitudinal.toFixed(2),text(v.request),text(v.release),
    v.scored?({u:'Unknown',s:'Seat',m:'Miss'})[v.rgb]:'No call',v.scored?(v.seated?'Seated':v.failures.map(k=>({bottom_flush:'Not flush',gripper_clear:'Gripper in way',footprint_fits:'Outside seat',stationary:'Moving',keyed_end_correct:'Key reversed'})[k]||k).join(' · ')):v.seated===null?'Unknown':('Stopped · '+v.exit.replaceAll('_',' '))
  ]));
  const fits={not_attempted:'No arrival',fit:'Measured',below_fit_range:'Below range',above_fit_range:'Above range',touches_frame:'Clipped'};
  $('handoff').innerHTML=table(['Attempt','Gap (mm)','Tilt (°)','Wrist height (mm)','Wrist fit','Optical alignment'],ex.map(v=>['#'+v.i,short(v.arrival_gap),short(v.pitch),short(v.span),fits[v.fit]||v.fit,v.alignment||'—']));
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
