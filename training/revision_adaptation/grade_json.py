"""Replay the registration with wire-format equality for donor tuples only."""
import json
from unittest.mock import patch
from . import evaluate,rank
from .protocol import OUT,REPORT,require,read,digest,HERE
from .sensors import store


def normalize(replayed):
    records=0
    for entry in replayed.values():
        for seed in entry["donors"].values():
            for command in seed.values():
                for name,triples in command.items():
                    require(all(type(t) is tuple and len(t)==3 for t in triples),"Donor type")
                    command[name]=[list(t) for t in triples]
                    records+=len(triples)
    return records


def replay(ids):
    sealed=OUT/"decisions.json"
    issue=read(sealed)
    actual=rank.run(ids)
    n=normalize(actual)
    require(n>=len(ids)*3*3*3*3,"Missing donors")
    require(actual==issue["scenes"],"Forecast, donor or decision drift")
    data=(json.dumps(issue|dict(scenes=actual),sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    require(data==sealed.read_bytes(),"Changed serialized ranking")
    store(REPORT/"wire-replay.json",dict(donor_triples=n,all_bytes_exact=True,
          issue_sha256=digest(sealed),grader=digest(HERE/"evaluate.py"),wrapper=digest(HERE/"grade_json.py")))
    return actual


if __name__=="__main__":
    require(read(REPORT/"boundary.json")["exact"],"Sensor replay required")
    with patch.object(evaluate,"run",replay):
        evaluate.grade()
