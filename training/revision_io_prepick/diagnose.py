"""Post-seal context only. Keep step-90 warnings out of all statistical comparisons."""
import csv
from collections import Counter
from .sensors import OUT, REPORT, BANKS, ROOT, read, require, verify, digest
from training.revision_study.receipts import write


def run():
    verify(ROOT, read(OUT/"results-lock.json"))
    verify(OUT, read(OUT/"sensor-lock.json"))
    bank = BANKS["current"]
    require(digest(bank/"measurement-lock.json") ==
            "270677d3e40a9f88bd5e7189306230703a13df6781230153de9f3b0e5bd0b94d", "Wrong warning study")
    verify(bank,read(bank/"measurement-lock.json"))
    signals = {r["reset"]+1:r for r in read(bank/"before-grades.json") if r["command"]==32}
    with (REPORT/"current.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(signals) == 24, "Incomplete diagnostic")
    counts, warned = Counter(), Counter()
    for r in rows:
        s = signals[int(r["reset"])]
        require(s["available"] and s["released"], "Missing +32 observation")
        counts[r["seated"]] += 1
        warned[r["seated"]] += int(s["warning"])
    result = dict(results_sha256=digest(OUT/"results-lock.json"), total=dict(counts), warnings=dict(warned))
    path = REPORT/"timing-only.json"
    if path.exists():
        require(read(path) == result,"Changed diagnostic")
    else:
        write(path,result)
    print(result)


if __name__ == "__main__":
    run()
