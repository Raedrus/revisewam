"""Self-contained inspection of original reader inputs and verified joins."""
import base64
import csv
import json

import cv2
import numpy as np
from .audit import STUDIES, REPORT, save, _arrival


def main():
    with (REPORT/"arrivals.csv").open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        trial=STUDIES[r["study"]].out/"trials"/r["trial"]
        crop=_arrival(trial).wrist.numpy().transpose(1,2,0)
        ok,data=cv2.imencode(".png",np.rint(crop[:,:,::-1]*255).astype(np.uint8))
        if not ok:
            raise ValueError("Cannot encode wrist crop")
        r["image"]=base64.b64encode(data).decode()
    html=(REPORT.parents[1]/"training/revision_arrival/template.html").read_text()
    save(REPORT/"inspect.html",html.replace("__ROWS__",json.dumps(rows)).encode())


if __name__=="__main__":
    main()
