"""Read only the closed trials. Render unmodified frames and audit terminal checks."""
from base64 import b64encode
from tools.routing_audit import table,save
from training.revision_routing.fresh import Transfer,Fresh
from training.revision_routing.fit import REPORT,require,read,verify,digest
from training.revision_discovery.data import checked_save
from training.revision_study.contracts import COMMANDS
from training.fixture_seat_evaluation.terminal import SeatGeometry,score_terminal


def panel(study):
    root=study.out
    verify(root,{"evaluated.sha256.json":read(root/"closed.json")["evaluation"]})
    verify(root,read(root/"evaluated.sha256.json"))
    ranking=read(root/"routing.json")
    require(read(root/"routing-readback.json")["digest"]==digest(root/"routing.json"),"Ranking mismatch")
    hits=[]
    for j in sorted(read(root/"results/rows.json"),key=lambda j:(j["reset"],-j["body_mm"],j["scene_id"])):
        sid=j["scene_id"]
        choices=ranking[sid]
        for i,cmd in enumerate(COMMANDS):
            tid=j["branches"][str(cmd)]
            verify(root,read(root/"audit/attempts"/tid/"receipt.json")["files_sha256"])
            gt=read(root/"audit/trials"/tid/"ground-truth.json")
            v=gt["verdict"]
            check=score_terminal(v["root_link_state_w"],SeatGeometry(**gt["seat_geometry"]),
                                 tip_z_m=v["tip_z_m"],finger_gap_m=v["finger_gap_m"])
            require(check==v and v["status"]==j["status"][i],"Terminal grade changed")
            hits.append(dict(scene=sid,reset=j["reset"],layout=j["layout"],body=j["body_mm"],trial=tid,command=cmd,
                     released=j["traces"][i]["released"],seated=v["success"],
                     corrected=sum(q["edge"]["choice"]==cmd for q in choices.values()),
                     original=sum(q["cases"]["current"]["keep"]["choice"]==cmd for q in choices.values()),
                     rule=sum(q["edge"]["rule"]==cmd for q in choices.values()),
                     max_height_mm=v["max_bottom_clearance_mm"],
                     past_x_limit_mm=1000*(v["footprint_xy_bounds_m"][1][0]-gt["seat_geometry"]["upper_xy_m"][0]),
                     **v["checks"]))
    return hits


def render(left):
    html=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReviseWAM · Left-rack test</title><style>
body{background:#f1f5f5;color:#153446;font:17px/1.48 system-ui;margin:4% auto;width:min(95%,1190px)}
h1{line-height:1.1;font-size:clamp(26px,4vw,48px)}h2{font-size:21px}p{max-width:850px}
article{background:white;padding:1.3em;margin:20px 0;border-radius:14px;break-inside:avoid}
div{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{display:block;width:100%;border-radius:5px}
small{color:#486470}figure{margin:0}strong{color:#a33c1c}.pass{color:#007260}
@media(max-width:650px){div{grid-template-columns:1fr}}
</style><body><small>REVISEWAM &nbsp; / &nbsp; ISAAC SIM &nbsp; / &nbsp; 12 DEC 2026</small>
<h1>Six releases, two successful seats</h1>
<p>Each row follows the grasp chosen by the fixed RGB correction. On the long base the original model picked +12 mm and withheld release. On the short base both methods picked +12 mm. All three seeds agreed. Every other attempted command withheld release.</p>
<p>These are recorded frames at separate stages. The last camera and the measurements below are for evaluation only. Open any image in a new tab to inspect it at full resolution.</p>''']
    root=Transfer().out
    require(sum(x["released"] for x in left)==6 and all(x["corrected"]==3*int(x["released"]) for x in left),
            "Release comparison changed")
    for r in left:
        if not r["released"]:
            continue
        sid,tid=r["scene"],r["trial"]
        start=root/"starts"/sid
        verify(start,read(start/"receipt.json"))
        result='<strong class="pass">Seated</strong>' if r['seated'] else '<strong>Failed after release</strong>'
        html.append(f'<article><h2>Pair {1+r["reset"]} · {r["body"]} mm base · +{r["command"]} mm &nbsp; {result}</h2><div>')
        for label,path in (("Workspace before pickup",start/"start-workspace.png"),
                           ("Wrist at arrival",root/"trials"/tid/"arrival-wrist.png"),
                           ("Settled part",root/"scoring"/tid/"settled-outcome.png")):
            data=b64encode(path.read_bytes()).decode()
            html.append(f'<figure><img alt="{label}" src="data:image/png;base64,{data}"><figcaption>{label}</figcaption></figure>')
        html.append(f'</div><p>Footprint past the +x seat edge &nbsp; <b>{r["past_x_limit_mm"]:+.2f} mm</b> &nbsp; · &nbsp; Highest bottom corner above floor &nbsp; <b>{abs(r["max_height_mm"]):.2f} mm</b></p><small>Trial {tid}</small></article>')
    checked_save(REPORT/"inspect.html",("\n".join(html)+"</body></html>").encode())


if __name__=="__main__":
    left=panel(Transfer())
    right=panel(Fresh())
    table("terminal.csv",left+right)
    render(left)
    fresh=read(REPORT/"fresh.json")["cases"]
    totals={arm:[sum(c["selected_hits"][s] if arm=="selected" else c["results"]["scores"][arm][s]
                  for c in fresh.values()) for s in range(3)] for arm in ["selected",*fresh["current"]["results"]["scores"]]}
    print(totals)
    outcomes={side:{k:sum(x[k] for x in rows if x["seated"]) for k in ("corrected","original","rule")}
              for side,rows in (("left",left),("right",right))}
    print(outcomes)
    save("comparison.json",dict(right_shared_case_hits_per_seed_out_of_48=totals,
                             edge_check_hits_summed_across_three_seeds=outcomes))
