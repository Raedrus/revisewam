"""One blind, CPU-only fold per process. Held predictions receive no labels."""

import sys
from multiprocessing.connection import Connection
import numpy as np
import torch

from training.revision_v2.contracts import check, serial, digest
from .model import SHAPES, Suite

WIDTH = sum(int(np.prod(s)) for s in SHAPES) * 4
TRAIN = 42
HELD = 14
FORBIDDEN = (
    "isaaclab",
    "sim",
    "training.revision_v225",
    "training.revision_v226_camera",
    "training.revision_v22.",
    "training.revision_v21.",
    "training.revision_v2.evaluate",
)


def guard(event, args):
    if event in (
        "open",
        "os.listdir",
        "os.scandir",
        "socket.__new__",
        "socket.connect",
        "os.system",
        "subprocess.Popen",
        "os.exec",
        "os.posix_spawn",
        "os.fork",
        "ctypes.dlopen",
    ):
        raise PermissionError("No external channel")
    if event == "import" and args[0].startswith(FORBIDDEN):
        raise PermissionError("Denied host module")


def decode(msg, fit):
    check(len(msg) == WIDTH + 8 * int(fit), "Illegal field or hidden target")
    a = np.frombuffer(msg, "<f4")
    fields = []
    offset = 0
    for shape in SHAPES:
        end = offset + int(np.prod(shape))
        fields.append(a[offset:end].reshape(shape))
        offset = end
    return fields, a[offset:]


def batch(link, n, fit):
    running = bytes(32)
    cols = []
    for _ in range(n):
        msg = link.recv_bytes(WIDTH + 8 * int(fit))
        running = bytes.fromhex(digest(running + msg))
        fields, target = decode(msg, fit)
        cols.append([*fields, target])
    *x, y = [np.stack(parts) for parts in zip(*cols, strict=True)]
    return x, y.astype(np.float64), running.hex()


def run(fd):
    link = Connection(fd)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    check(not any(name.startswith(FORBIDDEN) for name in sys.modules), "External model import")
    sys.addaudithook(guard)
    link.send_bytes(b"READY")
    inputs, y, key = batch(link, TRAIN, True)
    model = Suite(inputs, y)
    del inputs, y
    before = model.fingerprint()
    link.send_bytes(serial(dict(fit=key, state=before, loss=model.losses)))
    inputs, target, key = batch(link, HELD, False)
    check(target.size == 0, "Assessment labels crossed")
    output = model.grid(inputs)
    check(before == model.fingerprint(), "Online model change")
    link.send_bytes(serial(dict(inputs=key, state=before, grid=output)))


if __name__ == "__main__":
    run(int(sys.argv[1]))
