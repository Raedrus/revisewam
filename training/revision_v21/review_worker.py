"""Review process. The only request is four fixed-size uint8 RGB frames."""
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import struct
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check,load,digest,verify
from .review import Review21,VisualJudge21,encode,verdict

SIZE=4*960*1280*3
REPLY=struct.Struct("<c3f")


def pack(packet):
    check(type(packet) is Review21,"Typed review frames required")
    packet.__post_init__()
    return b"".join(x.tobytes() for x in (packet.empty_near,packet.empty_top,
                                          packet.settled_near,packet.settled_top))


def unpack(wire):
    check(type(wire) is bytes and len(wire)==SIZE,"Expected four RGB frames, no side channel")
    return Review21(*np.frombuffer(wire,np.uint8).reshape(4,960,1280,3))


@torch.inference_mode()
def assess(models,packet,cutoff):
    x,q=encode(packet)
    a,b=torch.tensor(x[None],device="cuda"),torch.tensor(q[None],device="cuda")
    p=torch.stack([m(a,b).softmax(-1) for m in models]).mean(0)[0].cpu().numpy()
    return REPLY.pack(verdict(p,q,cutoff).encode(),*p.tolist())


def serve(fd):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    channel=Connection(fd)
    folder=Path("frozen")
    config=load(folder/"seal.json")
    check(set(config)=={"weights","cutoff"} and len(config["weights"])==3 and
          set(config["weights"])=={"0.pt","1.pt","2.pt"} and .5<=config["cutoff"]<=1,
          "Invalid reviewer")
    verify(folder,config["weights"])
    models=[]
    for k in sorted(config["weights"]):
        net=VisualJudge21()
        net.load_state_dict(torch.load(folder/k,map_location="cpu",weights_only=True))
        models.append(net.eval().requires_grad_(False).cuda())
    identity=digest(folder/"seal.json")
    blank=unpack(bytes(SIZE))
    assess(models,blank,config["cutoff"])
    check(all(x not in sys.modules for x in ("sim","isaaclab","training.revision_v2.evaluate",
          "training.fixture_seat_evaluation","training.revision_v21.review_labels",
          "training.revision_v21.review_fit","training.revision_v21.external")),"Reviewer import leak")

    def deny(evt,args):
        if evt in ("open","os.listdir","os.scandir","subprocess.Popen","os.system","socket.connect","import"):
            raise PermissionError("Frozen reviewer cannot access external files or imports")
    sys.addaudithook(deny)
    try:
        Path("frozen/seal.json").read_bytes()
        raise AssertionError("Read unexpectedly succeeded")
    except PermissionError:
        pass
    channel.send_bytes(identity.encode())
    while True:
        wire=channel.recv_bytes(SIZE)
        if wire==b"":
            break
        channel.send_bytes(assess(models,unpack(wire),config["cutoff"]))
    channel.close()


if __name__=="__main__":
    serve(int(sys.argv[1]))
