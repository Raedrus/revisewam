"""Self-contained explorer of the actual per-seed tables. No external requests."""
import csv
import json

from .fit import REPORT
from training.revision_discovery.data import checked_save


def build():
    tables = {}
    for name in ("layers","forecasts","readout","controls"):
        with (REPORT/(name+".csv")).open() as f:
            tables[name] = list(csv.DictReader(f))
    html = ('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReviseWAM · Following the grip forecast</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#17344b;background:#f3f6f6;margin:0}
main{width:min(1020px,94%);margin:3em auto} small{color:#315d6c;letter-spacing:.07em}
h1{font-size:clamp(28px,4vw,44px);line-height:1.1;letter-spacing:-.04em;margin:.3em 0}
h2{line-height:1.15;font-size:21px;margin:.4em 0}p{max-width:800px}section,nav{border:1px solid #d6e3e5;
border-radius:12px;background:white;padding:1.2em;margin:1em 0}nav{display:flex;gap:1em;flex-wrap:wrap}
select{font:inherit;border:1px solid #bacacf;color:inherit;padding:.3em;border-radius:6px}
.bars{display:grid;grid-template-columns:minmax(120px,1fr) minmax(40px,1.8fr) 62px 76px;align-items:center;
gap:10px;margin:.45em 0;font-variant-numeric:tabular-nums;font-size:15px}
.bars b,.bars span{text-align:right} .bars i{display:block;background:#e8eeee;border-radius:4px;overflow:hidden}
.bar{height:14px;background:#087f78;border-radius:4px}.warn{background:#bb5c21}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}.cards div{background:#153449;color:white;
border-radius:10px;padding:1em}.cards b{display:block;font-size:30px}.cards span{color:#cee9ed}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e3ebed;
padding:.48em;text-align:right}td:first-child,th:first-child{text-align:left}th{color:#345868}a{color:#076963}
@media(max-width:600px){main{margin:1em auto}section{padding:.75em}.cards{grid-template-columns:1fr}
.bars{grid-template-columns:110px 1fr 48px 60px;font-size:12px;gap:5px}table{font-size:12px}td,th{padding:.3em}}
</style><main><small>REVISEWAM &nbsp; / &nbsp; DEVELOPMENT REPLAY &nbsp; / &nbsp; 12 DEC 2026</small>
<h1>Where the forecast loses the change in grip</h1>
<p>Both a pickup stop and a rack edge restrict sliding. The original forecaster predicts the effect of the familiar stop accurately. Its response to the rack is much smaller.</p>
<nav><label>Comparison &nbsp;<select id="cohort"><option value="alignment">Left rack · 12 pairs</option>
<option value="local">Local repeat · 3 pairs</option><option value="development">Old pickup stops · 12 triplets</option></select></label>
<label>Model &nbsp;<select id="seed"><option value="all">Mean of three seeds</option>
<option>0</option><option>1</option><option>2</option></select></label></nav>
<div id="summary" class="cards"></div>
<section><h2>How much of the measured change can a simple readout predict?</h2>
<p>Each row uses the same linear fitting procedure on 144 old pickups. A value of 100% means zero error on the paired grip differences. Zero is the error of predicting no change. Negative values are worse. Bars start at zero. Lower absolute grip error is better.</p>
<div class="bars"><strong>Readout input</strong><div></div><b>Gain</b><b>Error</b></div><div id="layers"></div>
<p>The base and wrist are parallel paths. Their features enter at different points. The wrist can capture a difference while still missing the absolute grip. The last row uses the actual frozen output directly.</p></section>
<section><h2>Which first choices seated the tab?</h2>
<p id="caption"></p><table><thead><tr><th>Method</th><th>Left / 24</th><th>Local / 6</th><th>Right / 12</th></tr></thead><tbody id="choices"></tbody></table>
<p>These rows reuse recorded executions. The workspace readout was examined after the layer results. It lost a previously successful choice on an earlier coverage test in seeds 0 and 2.</p></section>
<p>All predictions use start observations. Arrival readings serve as evaluation targets. Units are distances between four learned values, without physical calibration. No deployment change.</p>
</main><script>
const data=DATA;
const el=id=>document.getElementById(id);
const avg=(rows,key)=>rows.reduce((s,r)=>s+Number(r[key]),0)/rows.length;
const names={rgb16:'Workspace RGB · 16 × 16',conv32:'Conv 2 · pooled to 16 × 16',conv16:'Conv 3 · 16 × 16',conv8:'Conv 4 · 8 × 8',grid:'Grid branch',keypoints:'Keypoint branch',workspace:'Workspace embedding',wrist:'Wrist embedding',fusion:'Fused start',base_start:'Base start',base_lift:'Base predicted lift',grasp:'GRASP state',carry_input:'CARRY input'};
function show(){
 const seed=el('seed').value,c=el('cohort').value;
 const want=r=>seed==='all'||r.seed===seed;
 const f=data.forecasts.filter(r=>want(r)&&r.cohort===c&&r.mode==='v3');
 el('summary').innerHTML=[['Predicted grip change','predicted_change'],['Measured grip change','observed_change']].map(([title,key])=>'<div><span>'+title+'</span><b>'+avg(f,key).toFixed(3)+'</b>Mean Euclidean distance</div>').join('');
 el('layers').innerHTML=Object.entries({...names,v3:'Actual v3 forecast'}).map(([k,name])=>{
 const r=k==='v3'?f:data.layers.filter(r=>want(r)&&r.cohort===c&&r.layer===k);
 const gain=100*(1-avg(r,'delta_error'));
 return '<div class="bars"><div>'+name+'</div><i><div class="bar '+(k==='v3'?'warn':'')+'" style="width:'+Math.max(0,gain)+'%"></div></i><span>'+gain.toFixed(1)+'%</span><span>'+avg(r,'mse').toFixed(4)+'</span></div>'
 }).join('');
 el('caption').textContent='All three panels are shown. Counts '+(seed==='all'?'list seeds 0 / 1 / 2.':'show seed '+seed+'.');
 const methods=[['v3','Frozen v3'],['standard','Matched training'],['no_xy','No x/y channels'],['grid_only','Pooled CNN only'],['fine_grid','Finer spatial map'],['paired','Grip difference loss'],['decision','Score difference loss'],['rgb16','Simple workspace readout'],['ordered_color','Color without location'],['observed','Measured grip in hindsight']];
 el('choices').innerHTML=methods.map(([k,name])=>'<tr><td>'+name+'</td>'+['alignment','local','right'].map(g=>{
 const vals=(seed==='all'?['0','1','2']:[seed]).map(s=>['rgb16','ordered_color'].includes(k)?data.controls.filter(r=>r.mode===k&&r.seed===s&&r.cohort===g).reduce((x,r)=>x+Number(r.hit),0):data.forecasts.find(r=>r.mode===k&&r.seed===s&&r.cohort===g).hits);
 return '<td>'+vals.join(' / ')+'</td>'}).join('')+'</tr>').join('');
}
el('seed').onchange=el('cohort').onchange=show;show();</script></html>''')
    checked_save(REPORT/"inspect.html",html.replace("const data=DATA;", "const data="+json.dumps(tables,separators=(",",":"))+";").encode())


if __name__=="__main__":
    build()
