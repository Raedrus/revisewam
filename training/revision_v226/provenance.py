"""Offline identity, lineage and rights audit. No grade, secret key or simulator access."""

import json
from collections import Counter

from training.revision_v22.contracts import ROOT, check, digest, load, serial
from training.revision_v22.registry import Allocation, LANE, Registry, Source, authenticate

PLAN = ROOT / "plans/revision-v226-offline.json"
PLAN_SHA = "cfd84d4f64f7a601e9d65d233575a98f71c17002b1e1cbd206e3b2a850b5b34d"
ROSTERS_SHA = "868e7e2fc75657a17a20b128fd2fa4253f79a6b750f8f65861c0e5bb081edc5a"
PUBLIC = "5fbcce4e9720f652ae36a1d0d1f2bf02da2ba75ee64aaf73441dfce77b44b8da"
HEAD = "c59dbc07875d1b3087ad3a02c7d53f5dffcc44e42560a493c282d2bdaf0dd236"

# Closed assignment inventory, in signed predecessor order. Never glob later studies.
COHORTS = (
    ("22-release", "signed-demo-assignments", "place-demo"),
    ("22-release", "rollin-assignments", "place-practice"),
    ("22-release", "actor-valid-assignments", "place-validation"),
    ("22-release", "place-qualification-assignments", "place-qualification"),
    ("22-release", "matched-assignments", "matched-place"),
    ("22-stability", "opening-assignments", "opening-practice"),
    ("22-stability", "settling-assignments", "settling-practice"),
    ("22-stability", "refusal-assignments", "refusal-probe"),
    ("22-observer", "approach-assignments", "approach-practice"),
    ("22-coverage", "assignments", "learner-coverage"),
    ("22-coverage", "validation-assignments", "temporal-validation"),
    ("22-coordination", "practice-assignments", "coordination-practice"),
    ("22-continuation", "practice-assignments", "release-continuation"),
    ("22-completion", "validation-assignments", "completion-validation"),
    ("22-completion-response", "assignments", "completion-response"),
    ("22-carry-range", "assignments", "carry-range-practice"),
    ("22-carry-choice", "assignments", "carry-choice-validation"),
    ("221", "assignments", "v221-candidate-a"),
    ("221b", "assignments", "v221-candidate-b"),
    ("223", "assignments", "v223-exposure"),
    ("224", "schedule", "v224-timescales"),
    ("225", "practice", "v225-practice"),
    ("225", "live-schedule", "v225-release"),
    ("225", "v225-encounters-jobs", "v225-encounters"),
    ("225", "v225-later-jobs", "v225-later"),
    ("225", "matched/jobs", "v225-continuous"),
)


def report(version):
    return ROOT / f"reports/revision-v{version}-20261215"


def _verify(path, expected):
    check(digest(path) == expected, f"Changed dependency {path.name}")
    return expected


def plan():
    _verify(PLAN, PLAN_SHA)
    policy = load(PLAN)
    check(policy["version"] == "2.2.6" and policy["live_starts"] == 0 and
          not any(policy[k] for k in ("confirmation", "promotion", "seat_authority",
                                      "training_on_robot_data", "physical_claim", "policy_updates")),
          "Offline scope changed")
    # Opaque digest checks only, including the archived verification manifest.
    for name, expected in policy["digest"].items():
        _verify(ROOT / name, expected)
    return policy


def assignments():
    """Only assignment metadata, with ordered roster identities pinned in this module."""
    paths = {cycle: report(version) / (name+".json") for version, name, cycle in COHORTS}
    identity = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    check(len(paths) == 26 and digest(serial(identity)) == ROSTERS_SHA, "Changed assignment census")
    return {k: load(p)["rows"] for k, p in paths.items()}


def _book(cycle, rows, prior, directory):
    path = directory / f"{cycle}-allocation.json"
    cfg = load(path)
    check(cfg["public"] == PUBLIC and cfg["cycle"] == cycle and
          cfg["scope"] == digest(serial([cfg["plan"], cfg["rows"]])) and
          cfg["rows"] == digest(serial(rows)), "Unpinned allocation")
    items = tuple(Allocation(**a) for a in cfg["allocations"])
    for a, r in zip(items, rows, strict=True):
        check((a.parent, a.slot, a.role, a.cycle, a.bundle, a.preparation) ==
              (r["group"], r["slot"], r["role"], cycle, cfg["bundle"], digest(serial(r["jitter"]))),
              "Substituted assignment")
    b = Registry(bytes.fromhex(PUBLIC), cfg["scope"], cfg["parent"], cfg["created"],
                 items, bytes.fromhex(cfg["signature"]), prior=prior)
    check(b.root == cfg["root"], "Wrong allocation root")
    record = load(directory / f"{cycle}-sources.json")
    signature = bytes.fromhex(record.pop("signature"))
    authenticate(b.key, signature, serial(record))
    check(record["allocation"] == digest(path), "Detached source ledger")
    for receipt in record["records"]:
        values = dict(receipt["source"])
        for k in ("views", "sketches"):
            values[k] = tuple(values[k])
        b.ingest(Source(**values), receipt["stamp"], bytes.fromhex(receipt["signature"]))
    check(sorted(b.review) == list(map(tuple, record["pairs"])), "Changed duplicate review")
    if b.review:
        approval = record["distinct"]
        b.clear_distinct(approval["stamp"], bytes.fromhex(approval["signature"]))
    b.freeze(record["head"])
    return b


def _chain(rows):
    books = {}
    links = []
    for version, _, cycle in COHORTS:
        directory = report(version if version in ("223", "224", "225") else "22-release")
        b = _book(cycle, rows[cycle], tuple(books.values()), directory)
        books[cycle] = b
        links.append(dict(cycle=cycle, prior=b.previous, scope=b.plan, root=b.root, head=b.head,
                          slots=len(b.slots), parents=len(b.parents), ledger=str(directory.relative_to(ROOT))))
    check(links[-1]["head"] == HEAD, "Unexpected final signed head")
    return books, links

PRIOR = report("225")
OUT = ROOT / "outputs/revision-v225-20261215"
ARCHIVE = ROOT / "outputs/revision-v2-20261214"
RIGHTS = {
    "A_fit": "rack-free sensor pickup only, original fit role",
    "B_old_fit": "measured entry, fixture and opening/withdrawal only, no seating target",
    "route_fit": "factual branch only, no unexecuted alternatives",
}


def _history():
    """Check the model roots before following any child-controlled file names."""
    release = load(PRIOR / "release-bundle.json")
    child = load(PRIOR / "matched/bundle.json")
    check(not any(release[k] for k in ("qualified", "confirmation", "seating_fit"))
          and not child["promoted"] and not child["qualified"], "Historical scope changed")
    _verify(PRIOR / "release-bundle.json", child["parent"])
    _verify(PRIOR / "matched/design.json", child["scope"])
    _verify(OUT / "matched/memory.pt", child["memory"])
    for k, sha in release["files"].items():
        _verify(ROOT/k, sha)
    model = load(PRIOR / "models.json")
    check(not any(model[k] for k in ("confirmation", "qualified", "seating")), "Model scope")
    _verify(PRIOR / "model-authority.json", model["fit"])
    _verify(PRIOR / "practice-lock.json", model["roster"])
    for name, sha in model["artifacts"].items():
        _verify(ROOT/name, sha)
    auth = load(PRIOR / "model-authority.json")
    check(not any(auth[k] for k in ("confirmation", "privileged", "promotion", "seating")),
          "Unexpected privilege")
    _verify(ROOT / "plans/revision-v225-model.json", auth["plan"])
    _verify(PRIOR / "practice-authority.json", auth["practice"])
    practice = load(PRIOR / "practice-authority.json")
    check(set(practice["training_roles"]) == set(RIGHTS) and not practice["privileged"]
          and not practice["task_credit"] and not practice["reviewer"], "Changed lanes")
    check(load(PRIOR / "practice-lock.json")["authority"] == auth["practice"], "Practice lock")
    sources = auth["sources"]
    for path in (PRIOR / "practice.json", PRIOR / "v225-practice-allocation.json",
                 report("223") / "archive-authority.json", report("223") / "archive-manifest.json",
                 ROOT / "plans/revision-v225-practice.json", ROOT / "training/revision_v22/registry.py",
                 ROOT / "outputs/revision-v21-20261214/actors/bundle.json",
                 ARCHIVE / "cohorts/archive/schedule.json", ARCHIVE / "index/archive.json"):
        _verify(path, sources[str(path.relative_to(ROOT))])
    allocation = load(PRIOR / "v225-practice-allocation.json")
    check(allocation["bundle"] == practice["bundle"] and
          allocation["plan"] == digest(ROOT / "plans/revision-v225-practice.json"), "Practice identity")
    bc = ROOT / release["actor"]
    p1 = ROOT / release["p1"]
    original = ROOT / "outputs/revision-v21-20261214/actors"
    pieces = {k: v for k, v in load(original/"bundle.json").items() if k.startswith("P1-")}
    check(len(pieces) == 3 and pieces == load(p1/"bundle.json")
          and digest(original/"bundle.json") == practice["actor"], "PLACE selection drift")
    for path, files in ((original, pieces), (p1, pieces), (bc, load(bc/"bundle.json"))):
        for name, sha in files.items():
            _verify(path/name, sha)
    bc04 = bc.parent / "bc04"
    _verify(bc04/"bundle.json", load(bc/"fit.json")["parent"])
    for name in ("grasp.pt", "carry.pt"):
        _verify(bc/name, load(bc04/"bundle.json")[name])
    # Verify only declared code dependencies, never traverse legacy grading references.
    code = {k: sha for k, sha in sources.items() if k.startswith("training/") and k.endswith(".py")}
    for k, sha in code.items():
        _verify(ROOT/k, sha)
    return dict(model_authority=model["fit"], models=digest(PRIOR/"models.json"),
                practice_authority=auth["practice"], practice_lock=model["roster"],
                source_code_files=len(code), source_code_root=digest(serial(code)),
                bc05=digest(bc/"bundle.json"), bc04_parent=digest(bc04/"bundle.json"),
                p1=digest(p1/"bundle.json"), seeds=release["weights"],
                retrieval_parent=child["parent"], retrieval_memory=child["memory"])


def _archive(parents, images):
    catalog = load(report("223")/"archive-manifest.json")
    _verify(report("223")/"archive-authority.json", catalog["authority"])
    auth = load(report("223")/"archive-authority.json")
    schedule = load(ARCHIVE/"cohorts/archive/schedule.json")
    expected = {r["slot"]: r for r in schedule["rows"] if r["role"] == "A_fit"
                and r["draw"] in (0, 2, 4)}
    index = {e["slot"]: e for e in load(ARCHIVE/"index/archive.json")["entries"]}
    check(not catalog["eligible"] and not auth["fit"] and not auth["external"]
          and len(catalog["rows"]) == len(expected) == 42, "Historical fit scope")
    groups, size = set(), 0
    staged = ROOT / "outputs/revision-v223-20261215/staged-A"
    for row, entry in zip(catalog["rows"], auth["rows"], strict=True):
        slot = row["slot"]
        original = expected.pop(slot)
        group = original["group"]
        line = entry["lineage"]
        check(original["layout"] == "tray" and original["mode"] == "free"
              and original["gap"] is None and original["goal"] == entry["goal"]
              and row["recorded_exit"] == "pickup_only" and line["slot"] == slot
              and line["role"] == index[slot]["role"] == "A_fit"
              and line["parent"] == row["parent"] == index[slot]["group"] == group
              and line["source"] == index[slot]["seal"] == row["seal"]
              and group not in parents, "Invalid historical A lineage")
        groups.add(group)
        path = ARCHIVE / "slots" / slot / "seal.json"
        _verify(path, row["seal"])
        image = load(path)["start-workspace.png"]
        check(images.setdefault(image, group) == group, "Reused archive view")
        ticks = [row["packets"][t]["tick"] for t in ("reset", "lift", "arrival")]
        check(ticks[0] == 0 < ticks[1] < ticks[2], "Mixed packet timing")
        for kind in ("reset", "lift", "arrival"):
            p = staged / kind / (slot+".npz")
            _verify(p, row["packets"][kind]["sha"])
            size += p.stat().st_size
    check(len(groups) == 3 and not expected, "Archive coverage")
    return dict(records=42, parents=3, packet_bytes=size, manifest=digest(report("223")/"archive-manifest.json"),
                right=RIGHTS["A_fit"], scope="staged free A_fit draws 0, 2, 4 only")


def _practice(book, roster):
    lock = load(PRIOR/"practice-lock.json")
    check(lock["size"] == len(book.slots) == 154 and lock["head"] == book.head,
          "Practice ledger detached")
    result = {}
    for role, n in (("A_fit", 28), ("B_old_fit", 56), ("route_fit", 42)):
        path = PRIOR / f"index-{role}.json"
        index = load(path)
        check(index["role"] == role and len(index["rows"]) == n and
              index["authority"] == digest(PRIOR/"model-authority.json")
              and index["replay"] == digest(PRIOR/"practice-replay.json"), "Wrong role index")
        records = index["rows"]
        sources = book.authorize(role, "fit", LANE[role], [r["slot"] for r in records],
                                 cycle="v225-practice", expected=lock["head"])
        total = 0
        for x, src, job in zip(records, sources, (r for r in roster if r["role"] == role), strict=True):
            check(x["parent"] == job["group"] and x["role"] == role and
                  x["source"] == src.payload and x["slot"] == src.slot == job["slot"]
                  and x["started"] == src.begun and x["finished"] == src.finished
                  and src.finished < lock["created"] < index["time"]
                  and job["mode"] == "free" and job["gap"] is None
                  and job["layout"] in (("tray",) if role == "A_fit" else ("IO", "OI")),
                  "Role, timing or source mismatch")
            seal = OUT / "practice" / src.slot / "seal.json"
            _verify(seal, src.payload)
            check(src.views == (load(seal)["start-workspace.png"],), "Wrong signed reset")
            packet = OUT / "packets" / role / (src.slot+".pt")
            _verify(packet, x["sha"])
            total += packet.stat().st_size
        result[role] = dict(records=n, parents=len({r["parent"] for r in records}),
                            packet_bytes=total, manifest=digest(path), right=RIGHTS[role])
    return result


def audit():
    """Verify the pinned scope and eligible historical packet identities without loading tensors."""
    cfg = plan()
    history = _history()
    rows = assignments()
    books, links = _chain(rows)
    practice = _practice(books["v225-practice"], rows["v225-practice"])
    archive = _archive({k for b in books.values() for k in b.parents}, dict(books["v225-continuous"].views))
    return dict(scope="offline source identity and role eligibility only", version=cfg["version"],
                offline_plan_sha256=PLAN_SHA, roots=cfg["digest"], dependencies=history,
                signed_chain=links, public_key=PUBLIC, head=HEAD, rosters_sha256=ROSTERS_SHA,
                assigned=sum(len(b.slots) for b in books.values()), parents=sum(len(b.parents) for b in books.values()),
                practice=practice, archive=archive, new_fitting_authorized=False,
                authorized_starts=0, confirmation=False, end_to_end_training_lawfulness="NOT ESTABLISHED")


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
