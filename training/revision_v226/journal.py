"""Write-ahead control records. A completed mock transaction confers no motion credit."""
from dataclasses import dataclass

from training.revision_v2.contracts import check, digest, serial
from training.revision_v22.contracts import Observation22
from training.revision_v22.journal import Journal as _Journal, read


@dataclass(frozen=True, slots=True)
class Receipt:
    tick: int
    proposal: str
    readback: bytes
    observed: Observation22


class Journal(_Journal):
    """Exclusive creation, monotonically sequenced hash chain and fsync per record."""

    def append(self, kind, tick, payload):
        super().append(kind, tick, payload)
        return self.head

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def check_complete(path, registration, head):
    """Fail on a durable prefix left between selection, proposal and acknowledgement."""
    records = read(path, registration, head)
    check(records, "Empty attempt")
    expected = "decision"
    tick, before, key, next_sensor = 0, registration, None, None
    for row in records:
        d = row["data"]
        check(row["kind"] == expected and row["tick"] == tick, "Unmatched control record")
        if expected == "decision":
            check(d["tick"] == tick and (tick == 0 or d["observation"] == next_sensor),
                  "Changed sensor prefix")
            expected = "end" if d["selected"] is None else "proposal"
            key = d["wire"]
        elif expected == "proposal":
            check(d["decision"] == before and d["wire"] == key, "Unbound decoder")
            expected = "veto" if d["guard"]["veto"] else "applied"
            target = d["target"]
        elif expected == "applied":
            check(d["proposal"] == before and d["readback"] == target, "Wrong command receipt")
            next_sensor = d["next"]
            tick += 1
            expected = "decision"
        else:
            check(d["proposal"] == before, "Unbound veto")
            expected = "end"
        before = digest(serial(row))
    check(expected in ("decision", "end"), "Missing proposal or write")
    return records
