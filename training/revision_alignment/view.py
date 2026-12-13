"""Build an offline viewer using archived reader inputs, camera stills and audit tables."""
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from training.revision_arrival.audit import _arrival, save
from .audit import REPORT, Alignment, PRIMARY


def png(rgb):
    ok,data=cv2.imencode(".png",np.rint(rgb.numpy().transpose(1,2,0)[:,:,::-1]*255).astype(np.uint8))
    if not ok:
        raise ValueError("Crop encoding failed")
    return base64.b64encode(data).decode()


def main():
    out=Alignment().out
    with (REPORT/"common-nest.csv").open() as f:
        scores={(row["body"],row["grip_reset"],row["seed"],row["crop_reset"]):float(row["logit"])
                for row in csv.DictReader(f) if row["scope"]=="all"}
    with (REPORT/"trials.csv").open() as f:
        records=list(csv.DictReader(f))
    data=[]
    for row in records:
        b,r,tid=row["body"],row["reset"],row["trial"]
        if PRIMARY[int(b)]!=int(row["command"]):
            continue
        row["wrist"]=png(_arrival(out/"trials"/tid).wrist)
        image=out/"scoring"/tid/"settled-outcome.png"
        row["settled"]=base64.b64encode(image.read_bytes()).decode()
        if row["arrived"]=="True":
            row["common"]=[[scores[b,r,str(s),str(k)] for k in range(12)] for s in range(3)]
        data.append(row)
    html=Path(__file__).with_name("template.html").read_text()
    save(REPORT/"inspect.html",html.replace("__ARRIVALS__",json.dumps(data)).encode())


if __name__=="__main__":
    main()
