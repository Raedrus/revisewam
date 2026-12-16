"""All changes are in memory or a temporary copy of one artifact."""

import json
from html.parser import HTMLParser
import pytest
from handoff import check_v226 as h
from training.revision_v226 import viewer


def test_complete_closed_reports():
    assert h.check_reports(h.OUT) == dict(
        cases=18,
        journals=96,
        views=32,
        live_starts=0,
        promotion=False,
        real_RQ3="NOT RUN",
        phase_E="SEALED",
    )


def test_attacker_with_changed_command_or_prediction():
    r = h.read(h.OUT / "reset.json")
    ref = r["records"][0]
    head = h.read(h.OUT / "journals/reset.json")[0]["head"]
    records = h.read_journal(h.OUT / "journals/reset/00.jsonl", r["identity"], head)
    actor = records[0]["data"]["actor"]
    for mode in ("target", "height", "rerank", "payoff"):
        rows = json.loads(h.serial(records))
        d = rows[0]["data"]
        if mode == "target":
            rows[2]["data"]["readback"] = "00" * 36
        elif mode == "height":
            d["goals"][5] = d["goals"][6]
        elif mode == "rerank":
            d["scores"][2] = 1.0
        else:
            d["estimates"][0]["forecast"]["members"][0]["transport"] = 0.5
        # Recompute untrusted chain pointers and the decision digest too.
        rows[1]["data"]["decision"] = h.sha(h.serial(rows[0]))
        rows[2]["data"]["proposal"] = h.sha(h.serial(rows[1]))
        changed = dict(ref, decision=h.sha(h.serial(d)))
        with pytest.raises(ValueError):
            h.check_command(rows, changed, r["identity"], actor, nominal=True, neural=True)


def test_lost_view_and_false_live_claim(monkeypatch):
    reader = h.read
    for mode in ("omission", "false_success", "unqualified_reader", "missing_arm"):

        def poison(p):
            x = reader(p)
            if p == h.OUT / "reset.json":
                if mode == "omission":
                    x["records"].pop()
                if mode == "false_success":
                    x["actual_motion"] = True
            if p.name == "repair_fit.json":
                if mode == "unqualified_reader":
                    x["updates"]["EXTEND"]["hand_export"] = "forged"
                if mode == "missing_arm":
                    del x["updates"]["DYNAMICS"]
            return x

        monkeypatch.setattr(h, "read", poison)
        with pytest.raises(ValueError):
            h.check_reports(h.OUT)


def test_inspection_view_shows_entire_panel():
    class Index(HTMLParser):
        def handle_starttag(self, tag, attrs):
            tags.append((tag, dict(attrs)))

    tags = []
    data = viewer.render()
    assert data == (h.OUT / "replay.html").read_bytes()
    page = Index()
    page.feed(data.decode())
    page.close()
    assert sum(t == "details" for t, a in tags) == 8
    assert sum(a.get("class") == "mark" for _, a in tags) == 32
    assert len({a["href"] for t, a in tags if t == "a" and a["href"].endswith(".jsonl")}) == 32
