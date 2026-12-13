"""The two reserved matched comparisons, with original post-settle camera frames."""
import json
from pathlib import Path
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
report = Path(__file__).resolve().parents[1]
outputs = report.parents[1] / "outputs"
src = outputs / "clearance-repeat-film-20261212"
font = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
def face(size, weight="-Bold"):
    return ImageFont.truetype(font+weight+".ttf", size)

title, label, mono, large, body = face(34), face(23), face(24,"Mono"), face(48), face(30,"")
fg, dim, accent = "#edf4fa", "#adbfce", ["#ffbd8b","#82e0ce"]
base = Image.new("RGB", (1920,1080), "#0c1924")
def read(path):
    return json.loads(path.read_bytes())

def get(tag, condition):
    path = src / (tag+"-"+condition)
    row = read(path/"comparison.json")
    assert row["terminal_identical"] and row["place_identical"] and row["source_events"]==row["events"]
    assert row["pickup_samples_identical"] and row["frame_count"]==row["events"][-1]-29
    assert row["block"]==2 and row["layout"]==condition and row["command"]==(32 if condition=="tight" else 12)
    assert all(v==0 for k in ("delta_place","delta_enc") for v in row[k].values())
    original = outputs / ("revision-clearance-"+tag+"-20261212-v1")
    job, = [j for j in read(original/"results/rows.json") if j["scene_id"]==row["scene"]]
    cmd = row["command"]
    assert job["branches"][str(cmd)]==row["trial"] and job["repeat"]
    assert all(s["incumbent"]["choices"]["weighted"]==12 for s in job["seeds"].values())
    gt = read(original/"audit/trials"/row["trial"]/"ground-truth.json")["verdict"]
    assert gt["status"]==row["old_status"]
    role = "tested alternative" if cmd==32 else "v3 choice"
    text = f'{job["body_mm"]} mm base     /     {cmd:+d} mm grasp     /     {role}'
    return path, row, text, original/"scoring"/row["trial"]/"settled-outcome.png", gt

def compose(pipe, index, pair):
    heading = ("01    Initial test","02    Restricted replication")[index]
    for t in range(max(v[1]["frame_count"] for v in pair)):
        pic = base.copy()
        d = ImageDraw.Draw(pic)
        d.text((46,38), heading+"     /     Reserved repeat",font=title,anchor="lm",fill=fg)
        d.text((1874,38),f"REVISEWAM   /   ISAAC SIM REPLAY    1×    {t/30:05.2f} s",font=mono,anchor="rm",fill=dim)
        for k,view in enumerate(("ARM","GRIPPER","WRIST")):
            d.text((332+k*628,91),view,font=label,anchor="mm",fill=dim)
        for r,(path,row,text,_,_) in enumerate(pair):
            end=row["frame_count"]-1
            y=119+r*482
            for col,cam in enumerate(("workspace","comparison","wrist")):
                p=path/"frames"/f"{cam}-{min(end,t):04d}.jpg"
                v=cv2.resize(cv2.imread(str(p)),(572,429),interpolation=cv2.INTER_AREA)
                pic.paste(Image.fromarray(cv2.cvtColor(v,cv2.COLOR_BGR2RGB)),(46+col*628,y))
            phase=("END FRAME HELD" if t>end else "SETTLE" if t>=end-45 else "PLACE" if t>=row["events"][2]-30
                   else "CARRY" if t>=row["events"][1]-30 else "GRASP")
            d.text((46,y+454),text,font=label,anchor="lm",fill=accent[r])
            d.text((1874,y+454),phase,font=label,anchor="rm",fill=accent[r])
        pipe.write(pic.tobytes())
    pic = base.copy()
    d = ImageDraw.Draw(pic)
    d.text((60,66),heading+"     /     After withdrawal",font=title,fill=fg)
    d.text((1860,87),"ORIGINAL CAMERA STILLS     /     45 SETTLING TICKS",anchor="rm",font=mono,fill=dim)
    for r,(_,row,text,still,gt) in enumerate(pair):
        x=60+918*r
        d.text((x,174),text,font=label,fill=accent[r])
        pic.paste(Image.open(still).convert("RGB").crop((280,310,1000,740)).resize((882,527)),(x,225))
        d.text((x,788),gt["status"].upper(),font=large,fill="#82e0ce" if gt["success"] else "#ffbd8b")
        d.text((x,865),f'Bottom height spread    {gt["bottom_height_spread_mm"]:.2f} mm',font=body,fill=fg)
        d.text((x,920),"Footprint    "+("inside tolerance" if gt["checks"]["footprint_fits"] else "outside tolerance"),font=body,fill=fg)
    d.text((60,1003),"Maximum height spread  1.50 mm      /      Footprint tolerance  0.50 mm",font=mono,fill=dim)
    for _ in range(150):
        pipe.write(pic.tobytes())

pairs = [[get(tag,cond) for cond in ("tight","open")] for tag in ("design","replication")]
receipt = [d[1] for p in pairs for d in p]
(report/"replay-verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","30","-i","-",
       "-an","-c:v","libx264","-preset","fast","-threads","6","-crf","16","-vf","scale=out_color_matrix=bt709,format=yuv420p",
       "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-movflags","+faststart",
       "-metadata","title=ReviseWAM | Release and seating",str(report/"clearance-repeats.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for i,pair in enumerate(pairs):
        compose(proc.stdin,i,pair)
if proc.returncode:
    raise RuntimeError("Encoding failed")
