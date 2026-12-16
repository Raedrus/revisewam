"""Fixed-budget, paired mathematical fixtures. Never reads or scores task trials.

Each synthetic parent is a random sensor prefix. Two fictitious alternatives
alter the next tensor in different ways. A second control gives both the same
next tensor. No task stage, seat label or simulator exists in this exercise.
"""

from dataclasses import dataclass
from statistics import mean
import torch
from training.revision_v22.contracts import check, digest, serial, PANEL
from training.revision_v22.planning import describe
from training.revision_v22.decision import Option
from training.revision_v21.relabel import fingerprint
from .belief import Stream, Action, Belief, objective, PENALTIES
from .scope import plan, isolated_rng


@dataclass(frozen=True, slots=True)
class Batch:
    past: Stream
    action: Action
    future: Stream
    owner: torch.Tensor
    eligible: torch.Tensor
    branches: torch.Tensor
    duration: torch.Tensor
    continuation: torch.Tensor

    def identity(self):
        return digest(
            b"".join(
                x.contiguous().numpy().tobytes()
                for x in (
                    self.past.sensors,
                    self.past.station,
                    self.action.description,
                    self.action.effects,
                    self.future.sensors,
                    self.future.station,
                    self.owner,
                    self.eligible,
                    self.branches,
                    self.duration,
                    self.continuation,
                )
            )
        )


def sample(n, seed, *, offset=0):
    check(type(n) is int and n >= 2, "Insufficient artificial parents")
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=g)

    desc = describe([Option("GRASP", PANEL[0]), Option("GRASP", PANEL[3])], 800, 1110, "cpu")
    ids = torch.arange(n).repeat_interleave(2) + offset
    d = desc.repeat(n, 1)[:, None]
    source = draw(n, 4, 160).cumsum(1) / 2.0
    x = source.repeat_interleave(2, 0)
    static = draw(n, 1, 32).repeat_interleave(2, 0)
    past = Stream(x, static.expand(-1, 4, -1))
    # Same templates across folds. Only the synthetic sensor noise changes.
    basis = torch.Generator().manual_seed(233100)
    phi = torch.randn(10, 160, generator=basis)
    f = torch.randn(10, 64, generator=basis)
    effects = (d @ f * 0.2 + x[:, 3:, 96:]).tanh()
    next_sensor = 0.8 * x[:, 3:] + 0.4 * (d @ phi) + 0.05 * draw(n, 1, 160).repeat_interleave(2, 0)
    # Test labels for branch masking are functions of the artificial observation only.
    branch = (next_sensor[:, 0, 0] > -0.6).long() + (next_sensor[:, 0, 1] > -0.6).long()
    duration = 1 + next_sensor[:, 0, 2].abs()
    known = (next_sensor[:, 0, 3] > 0.0).float().masked_fill(branch != 2, torch.nan)
    return Batch(
        past,
        Action(d, effects),
        Stream(next_sensor, static),
        ids,
        (next_sensor[:, 0, 4] > -0.4).float(),
        branch,
        duration,
        known,
    )


def train(cfg, seed, variant, blind, examples):
    with isolated_rng(seed):
        model = Belief(blind=blind)
        init = fingerprint(model)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["start_lr"])
        losses = []
        for _ in range(cfg["steps"]):
            terms = objective(
                model,
                examples.past,
                examples.action,
                examples.future,
                examples.owner,
                torch.ones_like(examples.owner, dtype=torch.bool),
                penalty=variant,
                coefficient=cfg["penalty_weight"],
                branches=examples.branches,
                duration=examples.duration,
                eligible=examples.eligible,
                continuation=examples.continuation,
            )
            total = sum(terms.values())
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(total.detach()))
    model = model.eval().requires_grad_(False)
    return model, dict(
        first=losses[0],
        last=losses[-1],
        initial=init,
        fitted=fingerprint(model),
        curve=digest(serial(losses)),
        updates=len(losses),
    )


@torch.no_grad()
def measure(model, examples):
    past = model.observe(examples.past)
    out = model.predict(past.last, past.context[:, -1], examples.action)
    z = out.successor[:, 0]
    issued = digest(z.numpy().tobytes())
    # The target encoder and all diagnostics run only after predictions are fixed.
    y = model.observe(examples.future, past.hidden).last
    delta = z[::2] - z[1::2]
    target = y[::2] - y[1::2]
    blind = bool(model.hidden_action)
    if blind:
        check(torch.equal(z[::2], z[1::2]), "Blind arm has an action side channel")
    loss = lambda x: float(x.double().square().mean())
    var = torch.linalg.svdvals((past.last[::2] - past.last[::2].mean(0)).double())
    prob = var / var.sum().clamp_min(1.0e-12)
    rank = float(torch.exp(-(prob * prob.clamp_min(1.0e-12).log()).sum())) if var.sum() > 0 else 0.0
    aligned = (delta * target).sum(-1)
    return dict(
        prediction=issued,
        latent_mse=loss(z - y),
        persistence_mse=loss(past.last - y),
        contrast_mse=loss(delta - target),
        zero_contrast_mse=loss(target),
        null_pair_mse=loss(delta),
        rank=rank,
        positive=int((aligned > 0).sum()),
        ties=int((aligned == 0).sum()),
        pairs=len(delta),
        cosine=float(torch.nn.functional.cosine_similarity(delta, target).mean()),
    )


def audit():
    cfg = plan()["synthetic"]
    check(
        tuple(cfg["penalties"]) == PENALTIES and cfg["controls"] == ["action", "blind"],
        "Wrong study",
    )
    results = []
    for seed in cfg["seeds"]:
        data = sample(cfg["train_parents"], seed + 10)
        held = sample(cfg["test_parents"], seed + 100, offset=cfg["train_parents"])
        check(set(data.owner.tolist()).isdisjoint(held.owner.tolist()), "Parent overlap")
        for name in cfg["penalties"]:
            for mode in cfg["controls"]:
                m, training = train(cfg, seed, name, mode == "blind", data)
                results.append(
                    dict(
                        seed=seed,
                        variant=name,
                        model=mode,
                        training=training,
                        train_data=data.identity(),
                        test_data=held.identity(),
                        **measure(m, held)
                    )
                )
    for seed in cfg["seeds"]:
        same = [r for r in results if r["seed"] == seed]
        check(
            len({r["train_data"] for r in same}) == len({r["test_data"] for r in same}) == 1
            and all(
                len({r["training"]["initial"] for r in same if r["model"] == c}) == 1
                for c in cfg["controls"]
            ),
            "Unmatched optimization",
        )

    def avg(name, key):
        return mean(r[key] for r in results if r["variant"] == name and r["model"] == "action")

    return dict(
        scope="Generated paired tensor fixture. Synthetic training only. No selected winner.",
        caution="Learned target coordinates differ across fits. Rank and latent errors cannot determine task value.",
        robot_fits=0,
        physical_starts=0,
        active_model=None,
        results=results,
        means={
            v: {
                k: avg(v, k)
                for k in (
                    "cosine",
                    "rank",
                    "latent_mse",
                    "contrast_mse",
                    "zero_contrast_mse",
                    "null_pair_mse",
                )
            }
            for v in PENALTIES
        },
    )
