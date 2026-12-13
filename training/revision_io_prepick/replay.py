"""Repeat extraction in a scratch folder, keeping write-once receipts intact."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import sensors


def run():
    out = sensors.OUT
    sensors.verify(out, sensors.read(out/"sensor-lock.json"))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"protocol.json").write_bytes((out/"protocol.json").read_bytes())
        with patch.object(sensors,"OUT",root):
            sensors.run(False)
        sensors.require(sensors.digest(root/"sensors.json") == sensors.digest(out/"sensors.json"),
                        "Observation replay differs")


if __name__ == "__main__":
    run()
