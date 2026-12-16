"""Single-observation frozen GRASP dynamics. No fixture encoder or destination outcome is used."""

from multiprocessing.connection import Connection
import sys
import cv2, numpy as np, torch
from training.revision_v2.contracts import check
from training.revision_v22.contracts import PANEL
from training.revision_v22.controller import unpack, MAX_PACKET
from training.revision_v226 import boundary
from training.revision_v226.prediction import Predictor
from training.revision_v226_transfer.sense import MODES, N, unpack_prefix
from training.revision_v226_camera.predictor import guard, FORBIDDEN

DENY = (
    *FORBIDDEN,
    "training.revision_v226_redesign.lineage",
    "training.revision_v226_redesign.registration",
    "training.revision_v226_redesign.capture",
    "training.revision_v226_redesign.protocol",
    "training.revision_v226_support.registration",
    "training.revision_v226_support.measure",
)


@torch.inference_mode()
def reset(net, observation):
    check(observation.tick == observation.exposure == 0, "Future image")
    try:
        initial = boundary.localize(observation)
    except ValueError:
        return b""
    batch = net.predict(initial, PANEL)
    check(
        batch.indices == tuple(range(7))
        and batch.goals.numpy().tobytes() == b"".join(initial.goal(a) for a in PANEL),
        "Changed menu",
    )
    pred = np.asarray(
        [[member["arms"][key] for key in MODES] for member in batch.predictions], dtype="<f4"
    )
    prefix = (
        batch.key.contiguous().numpy().tobytes() + batch.goals.numpy().tobytes() + pred.tobytes()
    )
    unpack_prefix(prefix)
    # Camera-derived Z in metres is a separate field, not a modified motor target.
    return np.array([initial.center[2]], dtype="<f8").tobytes() + prefix


def serve(fd):
    link = Connection(fd)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    net = Predictor()
    torch.einsum("ij,jk->ik", torch.ones(1, 1), torch.ones(1, 1))
    check(
        not any(
            k.startswith(DENY) and k not in ("sim.workspace_mount", "sim.wrist_mount")
            for k in sys.modules
        ),
        "Host in camera path",
    )
    sys.addaudithook(guard)
    link.send_bytes(net.identity.encode())
    while True:
        raw = link.recv_bytes(MAX_PACKET)
        if not raw:
            return
        check(len(raw) == MAX_PACKET, "Sensor packet drift")
        o = unpack(raw, None)
        link.send_bytes(bytes.fromhex(o.key()) + reset(net, o))


if __name__ == "__main__":
    serve(int(sys.argv[1]))
