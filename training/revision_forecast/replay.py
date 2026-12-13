"""Rebuild into an isolated directory. Check provenance strings and tensors separately."""
import tempfile
from pathlib import Path
import torch
from . import fit
from .study import verify, require, read, OUT


def run():
    index=read(OUT/"fit.json")
    verify(OUT,index)
    with tempfile.TemporaryDirectory() as folder:
        dst=Path(folder)
        fit.OUT=dst
        try:
            fit.run()
        finally:
            fit.OUT=OUT
        require(set(read(dst/"fit.json"))==set(index),"Different artifact list")
        for name in index:
            if name.endswith(".pt"):
                a,b=[torch.load(d/name,weights_only=True,map_location="cpu") for d in (OUT,dst)]
                require(a["teacher"]==b["teacher"] and a["seed"]==b["seed"],"Teacher or seed changed")
                torch.testing.assert_close(a["maps"],b["maps"],rtol=0,atol=0)
            else:
                require((dst/name).read_bytes()==(OUT/name).read_bytes(),"Plan or trace mismatch")
    print("Exact readout replay")


if __name__=="__main__":
    run()
