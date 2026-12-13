"""Write a portable visual comparison from measured guide-study rows and raw RGB."""
from base64 import b64encode
import json
import numpy as np
from training.revision_qualification.protocol import Study, read, digest, verify, require, ROOT
from training.revision_study.receipts import publish

out=Study("guide").out
receipt=read(out/"closed.json")
require(digest(out/"evaluated.sha256.json")==receipt["evaluation"],"Stale results")
verify(out,read(out/"evaluated.sha256.json"))
rows=read(out/"results/rows.json")
evidence={}
for j in rows:
    sid=j["scene_id"]
    folder=out/"starts"/sid
    verify(folder,read(folder/"receipt.json"))
    img=b64encode((folder/"prepickup-nest-crop.png").read_bytes()).decode()
    data=dict(scene=sid, image=img, statuses=j["status"], gap=j["references"]["gap_aware"],
              model=[x["incumbent"]["choices"]["weighted"] for x in j["seeds"].values()])
    if j["side"]=="left":
        g=read(out/"interventions"/("grasp-"+j["branches"]["12"]+".json"))
        axis=np.asarray(g["axis_rgb"])
        axis/=np.linalg.norm(axis)
        frames=g["frames"][g["markers"]["light_close"]:g["markers"]["stroke_end"]+1]
        for field,key in [("finger","tip"),("tab","pose")]:
            points=np.asarray([f[key][:2] for f in frames])
            data[field]=np.round((points[0]-points)@axis*1000,4).tolist()
        data.update(offset=j["outcomes"][1]["held_offset"],release=j["traces"][1]["released"],
                    prediction=[x["incumbent"]["seat"][1] for x in j["seeds"].values()],
                    measured=[x["seat"][1] for x in j["observed"].values()])
    evidence.setdefault(j["reset"],{})[j["layout"]]=data

template="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReviseWAM · Two fixture effects</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#172f40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:36px 36px 70px}
header{border-bottom:1px solid #bdc9c7;padding-bottom:20px}h1,h2,h3{line-height:1.15;text-wrap:balance}
h1{font:600 clamp(30px,4vw,48px)/1.12 Georgia,serif;margin:12px 0 16px}
h2{font:600 28px/1.18 Georgia,serif;margin:28px 0 10px}h3{font-size:18px;margin:0 0 10px}
p{max-width:80ch;margin:8px 0 16px}.label{font-size:12px;color:#05685c;font-weight:750;letter-spacing:1.7px;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}article{border:1px solid #cad5d2;background:#fff;padding:20px}
nav{display:flex;gap:20px;flex-wrap:wrap;margin-top:18px}select{font:inherit;padding:4px 10px;border:1px solid #9fb1af;background:white;color:inherit}
img{max-width:100%;display:block;margin:0 auto}svg{display:block;width:100%;margin:4px 0 8px}small,footer{font-size:13px;color:#456072}footer{margin-top:30px;border-top:1px solid #b9cdcb;padding-top:15px}
dl{margin:0;font-variant-numeric:tabular-nums}dl div{display:flex;justify-content:space-between;border-top:1px solid #dee6e4;padding:6px 0;gap:8px}
dd{font-weight:700;margin:0;text-align:right}.ok{color:#036958}.miss{color:#9b3e22}
@media(max-width:700px){.grid{grid-template-columns:1fr}main{padding:18px 12px}article{padding:16px}h2{font-size:24px}}
</style>
<main><header><div class="label">ReviseWAM / Stage 3 / Isaac Sim development</div>
<h1>One rack can change two different things</h1>
<p>On the left, the base limits how far the tab travels during pickup. On the right, moving the guides changes which grip can seat it. Each block uses the same initial reset across all four scenes.</p>
<nav><label>Reset block <select id="block"><option value="0">0</option><option value="1">1</option><option value="2">2 · reserved repeat</option></select></label>
<label>Model seed <select id="seed"><option>0</option><option>1</option><option>2</option></select></label></nav></header>
<h2>1. What grip will the same +12 mm command deliver?</h2>
<p>The curves track measured motion along the commanded slide. Both start at the end of light closure. The hand forecast is made before pickup. The measured-grip score replaces it with the actual arrival reading after execution.</p>
<div id="left" class="grid"></div>
<p><small>Fingertip motion comes from encoders and forward kinematics. Tab motion comes from an evaluation-only simulator trace. Scores use the incumbent’s seating head before transport weighting. The two scores are predictions, not success rates.</small></p>
<h2>2. Which command seats the tab when the lip stays fixed?</h2>
<p>The lip stays at +32 mm. Both guide ends move by 11 mm. The displayed nest images are the recorded crops before resizing. Each result comes from a separate executed alternative.</p>
<div id="right" class="grid"></div>
<footer>12 December 2026 · Three development blocks · 12 starts · 36 executions · 30 Hz control. All data in this view come from revision-study-guide-dev-20261212-v1. The separate finish and rim controls are reported in the written analysis.</footer></main>
<script>
const panels=DATA, block=document.querySelector('#block'),seed=document.querySelector('#seed');
const signed=x=>(x>0?'+':'')+x+' mm';
const line=(label,value,cls='')=>'<div><dt>'+label+'</dt><dd class="'+cls+'">'+value+'</dd></div>';
const pic=(d,label)=>'<h3>'+label+'</h3><img width="384" height="256" style="height:auto" alt="'+label+' · pre-pickup image" src="data:image/png;base64,'+d.image+'">';
function chart(d){
 const x=i=>34+349*i/(d.tab.length-1), y=v=>147-v*4;
 let html='<svg viewBox="0 0 402 182" role="img" aria-label="Fingertip and tab displacement in millimetres throughout the slide"><g font-size="11" fill="#426072">';
 for(let v of [0,10,20,30])html+='<path d="M34 '+y(v)+'H383" stroke="#dce5e3"/><text x="10" y="'+(y(v)+4)+'">'+v+'</text>';
 for(let [key,color,label,offset] of [['finger','#233b70','Fingertips',35],['tab','#b64a1b','Tab',155]]){
 html+='<text x="'+offset+'" y="14" fill="'+color+'" font-weight="700">'+label+' (mm)</text><polyline fill="none" stroke="'+color+'" stroke-width="2.5" '+(key==='tab'?'stroke-dasharray="6 3"':'')+' points="'+d[key].map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'}
 return html+'<text x="34" y="165">Light close</text><text text-anchor="end" x="383" y="165">Slide end · '+((d.tab.length-1)/30).toFixed(2)+' s</text></g></svg>'}
function render(){
 const p=panels[block.value],s=Number(seed.value);
 document.querySelector('#left').innerHTML=['long','short'].map((key,i)=>{
 const d=p[key],ok=d.statuses[1]==='seated';
 return '<article>'+pic(d,i?'104 mm base':'142 mm base')+chart(d)+'<dl>'+line('Tab travel',d.tab.at(-1).toFixed(1)+' mm')+line('Arrival offset',d.offset.toFixed(1)+' mm')+line('Forecast seat score',d.prediction[s].toFixed(3))+line('Measured-grip score',d.measured[s].toFixed(3))+line('Release commanded',d.release?'Yes':'No')+line('Settled outcome',ok?'Seated':'Failed',ok?'ok':'miss')+'</dl></article>'}).join('');
 document.querySelector('#right').innerHTML=['IO','OI'].map((key,i)=>{
 const d=p[key];return '<article>'+pic(d,i?'Guide centers −35 and +24 mm':'Guide centers −24 and +35 mm')+'<dl>'+[-12,12,32].map((x,k)=>line(signed(x),d.statuses[k],d.statuses[k]==='seated'?'ok':'miss')).join('')+line('Incumbent choice',signed(d.model[s]))+line('RGB gap rule',signed(d.gap))+'</dl></article>'}).join('');
}
block.onchange=seed.onchange=render;render();
</script></html>"""
buf=template.replace("=DATA,", "="+json.dumps(evidence,sort_keys=True,allow_nan=False)+",").encode()
path=ROOT/"reports/revision-qualification-20261212/comparison.html"
if path.exists():
    require(path.read_bytes()==buf,"View mismatch")
else:
    publish(path,buf)
