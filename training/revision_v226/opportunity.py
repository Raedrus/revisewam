"""Evaluation-only sensor screen for §3.2. No scheduler, execution or grade input.

The caller must separately lock qualified sensor evidence, parent independence,
the matching rules and a scalar hold measurement with its minimum difference.
This arithmetic cannot attest to those prerequisites or authorize D2.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import isfinite

D1 = ((-12, 13), (0, 13), (12, 13), (12, 17), (22, 13), (32, 13), (32, 17))
D2 = ((0, 13), (12, 13), (12, 17), (32, 17))
HISTORICAL = ((-12, 13), (0, 13), (12, 13), (32, 13))
RACKS = ("IO", "OI")
PREPS = ("free", "flat2")  # Both without a pickup stop.
Action = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Assignment:
    slot: str
    parent: str
    preparation: str
    rack: str
    repeat: int
    action: Action

    def __post_init__(self):
        if not (all(type(x) is str and x for x in (self.slot, self.parent))
                and self.preparation in PREPS and self.rack in RACKS
                and type(self.repeat) is int and self.repeat in (0, 1)
                and type(self.action) is tuple and all(type(i) is int for i in self.action)
                and self.action in D1):
            raise ValueError("Invalid intervention")


@dataclass(frozen=True, slots=True)
class Trial:
    assignment: Assignment
    outcome: bool | None
    supported: bool
    matched: bool
    hold: float | None

    def __post_init__(self):
        if not (type(self.assignment) is Assignment and type(self.outcome) in (bool, type(None))
                and type(self.supported) is type(self.matched) is bool and
                (self.hold is None or (type(self.hold) in (float, int) and isfinite(self.hold)))):
            raise ValueError("Invalid sensor evidence")

    @property
    def reliable(self):
        return self.supported and self.matched


def _coverage(assigned, rows, actions):
    if (not all(type(x) is Assignment for x in assigned)
            or not all(type(x) is Trial for x in rows)):
        raise ValueError("Typed roster and sensor evidence required")
    parents = sorted({x.parent for x in assigned})
    keys = set(product(parents, PREPS, RACKS, range(2), actions))
    if (len(parents) != 4 or len(assigned) != len(keys) or len(rows) != len(keys)
            or len({x.slot for x in assigned}) != len(keys)
            or {(x.parent, x.preparation, x.rack, x.repeat, x.action) for x in assigned} != keys
            or {t.assignment for t in rows} != set(assigned)):
        raise ValueError("Missing, duplicated or substituted attempt")
    return parents


def _rates(rows):
    wins = sum(t.reliable and t.outcome is True for t in rows)
    losses = sum(t.reliable and t.outcome is False for t in rows)
    return dict(n=len(rows), confirmed=wins, losses=losses, unresolved=len(rows)-wins-losses,
                missing=sum(t.outcome is None for t in rows),
                unsupported=sum(not t.supported for t in rows),
                unmatched=sum(not t.matched for t in rows), rate=wins/len(rows))


def _pairs(parents, actions, evidence, minimum):
    pairs = []
    for rack, (a, b) in product(RACKS, combinations(actions, 2)):
        directions = []
        for free, flat in ((a, b), (b, a)):
            shared = []
            hold = {(action, sign): [] for action in (a, b) for sign in (-1, 1)}
            for parent in parents:
                f = evidence[parent, "free", rack]
                t = evidence[parent, "flat2", rack]
                if not (f[free]["win"] and f[flat]["loss"] and
                        t[flat]["win"] and t[free]["loss"]):
                    continue
                shared.append(parent)
                # Both repeated ranges must separate by the locked minimum, on
                # the same action and in the same direction across parents.
                for action in (a, b):
                    x, y = f[action]["hold"], t[action]["hold"]
                    if None in x+y:
                        continue
                    if min(x)-max(y) >= minimum:
                        hold[action, 1].append(parent)
                    if min(y)-max(x) >= minimum:
                        hold[action, -1].append(parent)
            witnesses = [dict(action=list(k), free_minus_flat2_sign=s, parents=ids)
                         for (k, s), ids in hold.items() if len(ids) >= 2]
            directions.append(dict(free=list(free), flat2=list(flat), shared=shared,
                                   hold_witnesses=witnesses, passes=bool(witnesses)))
        pairs.append(dict(rack=rack, actions=[list(a), list(b)], covered_by_D2=a in D2 and b in D2,
                          directions=directions))
    return pairs


def _panel(assigned, rows, actions, minimum):
    parents = _coverage(assigned, rows, actions)
    by_key = {(x.parent, x.preparation, x.rack, x.action, x.repeat): t
              for t in rows for x in (t.assignment,)}
    evidence = {}
    menus = []
    for key in product(parents, PREPS, RACKS):
        menu = evidence[key] = {}
        for action in actions:
            pair = [by_key[(*key, action, i)] for i in range(2)]
            yes = sum(t.reliable and t.outcome is True for t in pair)
            no = sum(t.reliable and t.outcome is False for t in pair)
            menu[action] = dict(action=list(action), win=yes == 2, loss=no == 2, potential=no == 0,
                                hold=[t.hold if t.reliable else None for t in pair])
        menus.append(dict(parent=key[0], preparation=key[1], rack=key[2],
                          all_failed=all(v["loss"] for v in menu.values()),
                          actions=list(menu.values())))
    n = len(evidence)
    envelope = sum(any(v["win"] for v in m.values()) for m in evidence.values())/n

    def table(indices):
        groups = {}
        for key, menu in evidence.items():
            groups.setdefault(tuple(key[i] for i in indices), []).append(menu)
        return sum(max(sum(m[a]["potential"] for m in group) for a in actions)
                   for group in groups.values())/n

    tables = dict(constant=table(()), rack=table((2,)), preparation=table((1,)),
                  rack_preparation=table((2, 1)))
    gaps = {k: envelope-t for k, t in tables.items()}
    pairs = _pairs(parents, actions, evidence, minimum)
    reversals = [dict(rack=pair["rack"], free=d["free"], flat2=d["flat2"])
                 for pair in pairs for d in pair["directions"] if d["passes"]]
    covered = [c for c in reversals if tuple(c["free"]) in D2 and tuple(c["flat2"]) in D2]
    passes = bool(reversals and gaps["rack"] >= .15 and gaps["rack_preparation"] > 0)
    return dict(parents=parents, actions=[list(a) for a in actions], attempts=_rates(rows),
                by_action=[dict(action=list(a), **_rates([t for t in rows
                                                        if t.assignment.action == a])) for a in actions],
                menus=menus, all_failed=sum(m["all_failed"] for m in menus), envelope=envelope,
                tables=tables, gaps=gaps, pairs=pairs, reversals=reversals, covered=covered,
                passes=passes)


def screen(assigned, rows, *, hold_minimum, replication=None):
    """Screen complete D1 and optionally independent D2 (roster, records).

    Missing results retain their original assignment as an explicit unknown.
    A missing assignment or row invalidates the panel. Neither the historical
    view nor a reversal outside the fixed subset can advance the D2 gate.
    """
    if type(hold_minimum) not in (float, int) or not isfinite(hold_minimum) or hold_minimum <= 0:
        raise ValueError("Require a prespecified positive sensor separation")
    assigned, rows = tuple(assigned), tuple(rows)
    first = _panel(assigned, rows, D1, hold_minimum)
    subset = _panel([x for x in assigned if x.action in HISTORICAL],
                    [t for t in rows if t.assignment.action in HISTORICAL], HISTORICAL, hold_minimum)
    gate = bool(first["passes"] and first["covered"])
    replicated = []
    second = None
    if replication is not None:
        if not gate:
            raise ValueError("D1 did not qualify for the fixed replication panel")
        roster, repeats = map(tuple, replication)
        second = _panel(roster, repeats, D2, hold_minimum)
        if (set(first["parents"]) & set(second["parents"])
                or {a.slot for a in roster} & {a.slot for a in assigned}):
            raise ValueError("Replication reused a parent or slot")
        replicated = [c for c in first["covered"] if c in second["covered"]]
    return dict(D1=first, dependent_historical_view=subset, D2=second, hold_minimum=hold_minimum,
                D1_gate=gate, D2_coverage_limitation=bool(first["reversals"] and not first["covered"]),
                replicated=replicated, scene_sensitive=bool(replicated and second["passes"]),
                seven_intent_controller_qualified=False, autonomous_credit=False)


def synthetic_panel(panel, law, *, pair=((12, 13), (12, 17)), rack="IO"):
    """Fabricated sensor packets for exercising the analysis, never a live roster."""
    actions = {"D1": D1, "D2": D2}[panel]
    roster, rows = [], []
    for g, prep, side, rep, action in product(range(4), PREPS, RACKS, range(2), actions):
        x = Assignment(f"mock-{panel}-{len(roster)}", f"mock-{panel}-{g}", prep, side, rep, action)
        flat = prep == "flat2"
        index = 2*int(side == "OI") + int(flat)
        fallback = next(a for a in D2 if a not in pair)
        winner = {
            "constant": actions[0],
            "fixture": actions[int(side == "OI")],
            "four_cell": actions[index],
            "disjoint": (actions[int(flat)] if (g >= 2) == flat else None),
            "height_only": (32 if flat else 12, 17),
            "matched": pair[int(flat)] if g < 2 and side == rack else fallback,
        }[law]
        roster.append(x)
        rows.append(Trial(x, action == winner, True, True, float(flat)))
    return roster, rows


def synthetic_report():
    """No physical assignments. Includes all pair directions and adverse denominators."""
    cases = {}
    for law in ("constant", "fixture", "four_cell", "disjoint", "height_only", "matched"):
        replication = synthetic_panel("D2", law) if law == "matched" else None
        cases[law] = screen(*synthetic_panel("D1", law), hold_minimum=.5, replication=replication)
    return dict(scope="synthetic arithmetic only", assigned_physical_starts=0,
                unresolved_prerequisites=["qualified sensor and hold metric", "signed independent rosters",
                                          "matching tolerances", "resource clearance"], cases=cases)
