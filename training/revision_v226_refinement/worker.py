"""One isolated CPU fold. No scoring or simulator interfaces."""

from multiprocessing.connection import Connection
import sys
from training.revision_v2.contracts import check, digest, serial
from training.revision_v226_release.worker import guard
from training.revision_v226_transfer.pickup import ROW, MENU, HAND_SIZE, warm
from training.revision_v226_transfer.reader import HAND, widths, nbytes
from . import support, conditional


def serve(fd):
    link = Connection(fd)
    warm()
    forbidden = (
        "isaaclab",
        "sim.scene",
        "training.revision_v225.",
        "training.revision_v226_transfer.events",
        "training.revision_v226_transfer.after",
        "training.revision_v226_refinement.study",
    )
    check(not any(k.startswith(forbidden) for k in sys.modules), "Host code in trainer")
    sys.addaudithook(lambda event, args: None if link.closed else guard(event, args))
    try:
        link.send_bytes(b"READY")
        sizes = (
            nbytes(widths(HAND)),
            42 * 4 * HAND_SIZE,
            42,
            28 * 4 * HAND_SIZE,
            28,
            28 * 4 * ROW,
            28,
        )
        chunks = [link.recv_bytes(n) for n in sizes]
        info = support.decode(chunks)
        link.send_bytes(serial(dict(inputs=[digest(p) for p in chunks], dictionary=info)))
        check(link.recv_bytes(5) == b"TRAIN", "Unsupported basis")
        params, notes = conditional.learn(chunks[-2], info, chunks[4])
        del chunks
        link.send_bytes(serial(notes))
        query = link.recv_bytes(42 * 4 * MENU)
        out = conditional.predict(params, query)
        link.send_bytes(bytes.fromhex(digest(query)) + out.numpy().tobytes())
    finally:
        link.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
