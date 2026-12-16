"""No-motion diagnostic with the pinned learned 2.2.4/5 component weights.

A restricted reset graph can forecast opening and withdrawal. It has no seat
output, alternate scoring arm, retrieval table, ready-to-use motor permissions
or access to logged outcomes. Only the test harness owns recorded observations.
"""

from collections import Counter

from pathlib import Path
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial, TICKS
from training.revision_v22.contracts import PANEL
from training.revision_v225 import port, models, sensors
from . import boundary, planner
from .bounds import certificate
from .dispatch import Estimate
from .prediction import Predictor

PARENT = "875c6728272bc05daaa4bb45ba0d827bcd4fd51f005f9f1d1a58dfecbe24620e"


def load_frozen():
    # Trusted loader. Only the two scoped state dicts leave it. No saved
    # retrieval data, command labels or direct/option value heads are retained.
    check(digest(port.BUNDLE) == PARENT, "Unpinned development parent")
    key, paths = port.production()
    check(key == PARENT and len(paths["weights"]) == 3, "Incomplete ensemble")
    members = []
    for path in paths["weights"]:
        raw = torch.load(path, weights_only=True, map_location="cpu")
        a = raw["forecast"]
        forecast = models.frozen(models.GraspForecast, a, len(a["centres"]))
        scorer = models.frozen(models.Response, raw["response"]["both"])
        check(
            torch.equal(forecast.survival, torch.full((7,), 0.9)) and bool(scorer.estimated.all()),
            "Unexpected old release support",
        )
        members.append((forecast, scorer))
    return tuple(members)


def release_scores(p, s, ow):
    """Conditional O and W given O. No assumption about a downstream seat."""
    check(
        p.ndim == 2
        and s.shape == (len(p),)
        and ow.shape == (p.size(1), 2)
        and all(
            not x.requires_grad and torch.isfinite(x).all() and ((0 <= x) & (x <= 1)).all()
            for x in (p, s, ow)
        )
        and torch.allclose(p.sum(1), torch.ones_like(s), rtol=0, atol=1.0e-6),
        "Unsupported release forecast",
    )
    return s * (p @ ow.prod(1))


class FrozenReset:
    """Diagnostic only. A fresh reset can rank the legacy anchors from observations."""

    def __init__(self, engine):
        self.effects = engine
        self.members = load_frozen()
        self.identity = digest(
            serial(
                [
                    "rw226/restricted-release/1",
                    PARENT,
                    engine.identity,
                    digest(Path(__file__)),
                    digest(Path(planner.__file__)),
                ]
            )
        )

    @torch.inference_mode()
    def predict(self, pickup, panel, fixture):
        check(
            type(pickup) is boundary.Pickup and panel and set(panel) <= set(PANEL),
            "Unqualified grasp or missing local observation",
        )
        batch = self.effects.predict(pickup, panel)
        rows = []
        for seed, (network, head) in enumerate(self.members):
            prefix = batch.prefix(seed)
            p = network(prefix)
            # All old anchors have the same transport frequency. It can never
            # resolve a tie. Do not extrapolate this prior to interior actions.
            s = network.survival[0].expand(len(p))
            context = head.fixture(*(x[None] for x in fixture))
            codes = network.centres
            v = tuple(x.expand(len(codes), *x.shape[1:]) for x in context)
            logits, _ = head.query(codes, v)
            ow = logits.sigmoid()
            scores = release_scores(p, s, ow)
            rows.append((p, s, ow, scores, prefix.lift_summary))
        return batch, rows

    def _record(self, batch):
        pass

    @torch.inference_mode()
    def evaluate(self, obs, ledger, options, goals, pickup):
        check(
            obs.exposure == obs.tick == 0 and not any(ledger.issued) and ledger.active is None,
            "Only reset diagnostics authorized",
        )
        result = [Estimate(None, "no_qualified_continuation", {}) for _ in options]
        positions = [i for i, o in enumerate(options) if o.skill == "GRASP" and o.intent in PANEL]
        if pickup is None or not positions:
            return result
        panel = tuple(options[i].intent for i in positions)
        check(
            all(goals[i] == pickup.goal(options[i].intent) for i in positions),
            "Goal changed before forecasting",
        )
        v = sensors.fixture(self.effects.net, obs.workspace)
        batch, rows = self.predict(pickup, panel, v)
        for j, i in enumerate(positions):
            members = [
                dict(
                    distribution=p[j].tolist(),
                    transport=float(s[j]),
                    conditional_ow=ow.tolist(),
                    release_value=float(scores[j]),
                    predicted_effect=summary[j].tolist(),
                )
                for p, s, ow, scores, summary in rows
            ]
            # This is the integrated terminal branch. No continuation or independent
            # learned duration is inferred for it, and no hidden preference is added.
            per_seed = []
            for row in members:
                outcome = planner.Prospect(
                    tuple(row["distribution"]), tuple(map(tuple, row["conditional_ow"]))
                )
                per_seed.append(row["transport"] * outcome.value(2))
            check(
                np.allclose(per_seed, [m["release_value"] for m in members], rtol=0, atol=1.0e-6),
                "Backup differs from tensor implementation",
            )
            value = sum(per_seed) / len(per_seed)
            result[i] = Estimate(
                value,
                None,
                dict(
                    endpoint="opening_and_withdrawal",
                    restricted_input=batch.observation,
                    members=members,
                ),
            )
        # Offline collector instantiates a separate tap. The predictor has no method
        # for reading the tap back or using another controller's ranking.
        self._record(batch)

        return result


def explain(estimates):
    by_member = lambda key: np.asarray(
        [[a.forecast["members"][k][key] for a in estimates] for k in range(3)]
    )
    p = by_member("distribution")
    s = by_member("transport")
    ow = by_member("conditional_ow")
    q = ow.prod(-1)
    check(np.array_equal(q, np.broadcast_to(q[:, :1], q.shape)), "Action enters response directly")
    check(np.isfinite(ow).all() and ((ow >= 0) & (ow <= 1)).all(), "Invalid factor")
    score = np.array([x.value for x in estimates])
    check(
        np.allclose(score, (s * (p * q).sum(-1)).mean(0), rtol=0, atol=1.0e-6),
        "Unexplained value path",
    )
    bound = certificate(q, p > 0, s, p)
    uniform = (s * q.mean(-1)).mean(0)
    return dict(
        values=score.tolist(),
        scores_without_effect=uniform.tolist(),
        nominal=bound["winner"],
        uniform=int(uniform.argmax()) if uniform.max() > 0 else None,
        possible=bound["possible_flip"],
        max_shift=float(abs(score - uniform).max()),
        winner_range_gap=bound["gap"],
    )


class _ReplayPolicy(FrozenReset):
    """One-way audit tap. Read only after Controller has committed to its write."""

    def _record(self, batch):
        self.retained = batch

    @torch.inference_mode()
    def controls(self, estimates):
        # Partial substitutions of the first 12 effects in the legacy prefix.
        # Their remaining summary still contains action and visual information.
        # No intervention here is a retrained dynamics ablation.
        batch, self.retained = self.retained, None
        results = {}
        for mode in ("main", "direct", "blind", "fast", "slow", "hidden"):
            scores = []
            for k, (net, _) in enumerate(self.members):
                prior = net(batch.prefix(k, mode))
                member = estimates[0].forecast["members"][k]
                factors = tuple(map(tuple, member["conditional_ow"]))
                scores.append(
                    [
                        member["transport"] * planner.Prospect(tuple(p), factors).value(2)
                        for p in prior.tolist()
                    ]
                )
            mean = np.asarray([sum(col) / len(scores) for col in zip(*scores, strict=True)])
            if mode == "main":
                check(
                    mean.tolist() == [x.value for x in estimates],
                    "Different aggregation or nominal predictor during substitution",
                )
                continue
            results[mode] = dict(
                scores=mean.tolist(), choice=int(mean.argmax()) if float(mean.max()) > 0 else None
            )
        return results


def audit(engine=None, journal_dir=None):
    """Independent first command parity. No recorded action or grade is an input."""
    from . import control_replay as replay
    from .journal import Journal, check_complete
    from .dispatch import Controller, Option
    from training.revision_v22.planning import Ledger
    from training.revision_v22.invocation import request
    from tempfile import TemporaryDirectory

    torch.set_num_threads(1)
    agent = _ReplayPolicy(Predictor() if engine is None else engine)
    attempts = []
    with replay.isolated_actor() as actor, TemporaryDirectory(prefix="rw226-restricted-") as tmp:
        folder = Path(tmp)
        if journal_dir is not None:
            folder = Path(journal_dir)
            folder.mkdir(parents=True, exist_ok=False)
        for i, obs in enumerate(replay.observations()):
            writer = replay.MockWriter(obs)
            path = folder / f"{i:02d}.jsonl"
            with Journal(path, agent.identity) as book:
                controller = Controller(agent, actor, writer, book)
                decision = controller.step(obs)
            records = check_complete(path, agent.identity, book.head)
            row = dict(
                observation=obs.key(),
                decision=digest(serial(decision)),
                applied_to_mock=bool(writer.calls),
                chosen=None,
            )
            if decision["selected"] is not None:
                ix = decision["selected"]
                check(decision["skill"] == "GRASP" and 0 <= ix < len(PANEL), "Not a pickup")
                option = Option("GRASP", PANEL[ix])
                packet, pixel, mode = request(obs, option, Ledger(sum(TICKS)), None)
                raw, signature = actor.predict(packet, pixel, mode)
                proposal = records[1]["data"]
                check(
                    signature == decision["wire"]
                    and raw.tobytes() == np.array(proposal["raw"], "<f4").tobytes()
                    and decision["goal"] == packet.goal.tobytes().hex(),
                    "Selected actor mismatch",
                )
                row.update(
                    chosen=ix,
                    goal=decision["goal"],
                    wire=signature,
                    raw=digest(raw.tobytes()),
                    guard=proposal["guard"],
                    target=proposal["target"],
                )
            estimates = [Estimate(**x) for x in decision["estimates"][:7]]
            if all(x.reason is None for x in estimates):
                diagnostic = explain(estimates)
                check(diagnostic["nominal"] == row["chosen"], "Diagnostics changed selection")
                row.update(diagnostic, substitutions=agent.controls(estimates))
            if journal_dir is not None:
                row["head"] = book.head
            attempts.append(row)
    check(
        len(attempts) == 32
        and digest(serial(sorted(r["observation"] for r in attempts)))
        == "29d328b1ea0abf7f9ef383614277c3bdb3ba30a10c36ec0244d1907ccab18161",
        "Incomplete replay inventory",
    )
    return dict(
        identity=agent.identity,
        scope="Frozen neural release diagnostic, first proposal only",
        actual_motion=False,
        mock_writes=sum(r["applied_to_mock"] for r in attempts),
        n=len(attempts),
        partial_substitution_changes={
            name: sum(
                r["substitutions"][name]["choice"] != r["chosen"]
                for r in attempts
                if "substitutions" in r
            )
            for name in ("direct", "blind", "fast", "slow", "hidden")
        },
        scored=sum("possible" in r for r in attempts),
        exact_backup_replays=sum("substitutions" in r for r in attempts),
        selected=dict(Counter(str(r["chosen"]) for r in attempts)),
        uniform_changed=sum(r["uniform"] != r["chosen"] for r in attempts if "uniform" in r),
        weighting_can_change=sum(bool(r.get("possible")) for r in attempts),
        panel=[[a.x, a.z] for a in PANEL],
        promoted=False,
        seating=False,
        records=attempts,
    )
