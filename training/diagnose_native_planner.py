"""Compare native MPPI and matched candidate scores on validation observations before grasp."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .round2 import CACHE, DATA, RUN, make, pack


def read_json(path):
    return json.loads(path.read_text())


def arm_bounds(train):
    actions = []
    for entry in train:
        if entry["split"] == "train" and entry["cohort"] == "demonstration" and entry["result"]["success"]:
            with np.load(CACHE / entry["episode_id"] / "local.npz") as labels:
                actions.append(labels["action"][1:, :7])
    bounds = np.quantile(np.concatenate(actions), [.005, .995], axis=0)
    return torch.as_tensor(bounds, device="cuda", dtype=torch.float32)


def replan(agent, obs, seed, bounds):
    """Record candidate populations and the exact selected stochastic elite. Reset the warm start."""
    from common import math

    iterations = []
    final = {}
    native_score = agent._estimate_value
    draw_elite = math.gumbel_softmax_sample

    def score(z, actions, task):
        if bounds is not None:
            # Modify the actual sample before scoring AND before the native elite distribution update.
            actions[:, :, :7].clamp_(bounds[0], bounds[1])
        applied = actions.clone()
        applied[:, :, 7] = torch.where(applied[:, :, 7] >= 0, 1., -1.)
        values = native_score(z, applied, task)
        assert torch.isfinite(values).all()
        elites = values[:, 0].topk(agent.cfg.num_elites).indices
        iterations.append(dict(candidate_closes=int((applied[0,:,7] < 0).sum()),
                               elite_closes=int((applied[0,elites,7] < 0).sum())))
        final.update(z=z[:1].clone(), plans=applied[:,elites].clone())
        return values

    def select(prob):
        chosen = draw_elite(prob)
        final["chosen"] = int(chosen.item())
        return chosen

    with patch.object(agent, "_estimate_value", score), patch.object(math, "gumbel_softmax_sample", select):
        torch.manual_seed(seed)
        act = agent.act(obs, t0=True, eval_mode=True)
    chosen = final["plans"][:, final["chosen"]]
    assert torch.equal(act[:7], chosen[0,:7].cpu())
    assert bool(act[7]>=0) == bool(chosen[0,7]>=0)
    return final["z"], chosen, final["plans"][:,0], dict(iterations=iterations, action=act.tolist())


def components(agent, encoded, plan, seed):
    """Use 64 common stochastic tail actions, averaging all five Q heads (expected random pair)."""
    from common.math import two_hot_inv

    model = agent.model
    z = encoded.repeat(64, 1)
    reward = z.new_zeros((64, 1))
    alive = torch.ones_like(reward)
    discount = 1.
    for a in plan:
        repeated = a.expand(64, -1)
        reward += discount * alive * two_hot_inv(model.reward(z, repeated, None), agent.cfg)
        z = model.next(z, repeated, None)
        if agent.cfg.episodic:
            alive *= (model.termination(z, None) <= .5)
        discount *= agent.discount
    torch.manual_seed(seed)
    tail, _ = model.pi(z, None)
    q = two_hot_inv(model.Q(z, tail, None, return_type="all"), agent.cfg).mean(0)
    bootstrap = discount * alive * q
    return dict(reward=float(reward.mean()), bootstrap=float(bootstrap.mean()), total=float((reward+bootstrap).mean()))


def physical_gap(layout_path):
    rows = [json.loads(line) for line in layout_path.open()]
    row = rows[150]
    return float(np.linalg.norm(np.asarray(row["hand_pos_m"])[:2]-np.asarray(row["cube_pos_m"])[:2]))


@torch.no_grad()
def main():
    index = read_json(DATA / "index.json")
    bounds = arm_bounds(index)
    selected = read_json(RUN / "selected.json")
    checkpoint = RUN / selected["checkpoint"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == selected["sha256"]
    agent = make(read_json(CACHE / "manifest.json"), 256)
    agent.load(str(checkpoint))
    agent.model.eval()
    heldout = {}
    for entry in index:
        if entry["split"] == "validation" and entry["result"]["success"]:
            heldout.setdefault(entry["layout_id"], entry)
    rows = []
    for i, (layout, entry) in enumerate(heldout.items()):
        episode = CACHE / entry["episode_id"]
        with np.load(episode / "local.npz") as labels:
            q, actions = labels["q"], labels["action"]
        before = int(np.flatnonzero(actions[:,7] < 0)[0])-1
        images = np.load(episode / "rgb.npy", mmap_mode="r")
        obs = pack(torch.from_numpy(images[before-2:before+1].copy()).reshape(18,64,64), torch.tensor(q[before]))
        expert = torch.as_tensor(actions[before+1:before+4], device="cuda")
        assert (expert[:,7] == -1).all()
        opened = expert.clone()
        opened[:,7] = 1.
        seed = 101+i
        z, executed, best, native = replan(agent, obs, seed, None)
        z2, limited, _, bounded = replan(agent, obs, seed, bounds)
        assert torch.equal(z,z2)
        model_scores = {name:components(agent, z, arm_plan, seed+1000) for name,arm_plan in (
            ("sampled_native_elite",executed),("highest_native_elite",best),
            ("recorded_close",expert),("same_recorded_arm_open",opened),("sampled_bounded_elite",limited))}
        _, actor = agent.model.pi(z, None)
        rows.append(dict(layout=layout,episode=entry["episode_id"],observation_row=before,seed=seed,
                         native=native, bounded=bounded, actor_gripper_mean=float(actor["mean"][0,7]),
                         fixed_latent_scores=model_scores,
                         native_wrist_cube_xy_gap_m_at_tick150=physical_gap(RUN/"native"/"validation"/layout/"trajectory.jsonl"),
                         teacher_wrist_cube_xy_gap_m_at_tick150=physical_gap(DATA/entry["path"]/"trajectory.jsonl")))
    out = RUN / "native_diagnosis" / "planner.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(checkpoint_sha256=selected["sha256"], phase="last recorded observation before first gripper close",
        source="one successful recorded validation trajectory per unique layout; isolated replans with fresh search warm start; no test data",
        score_method="exact MPC-encoded state; rescore 3 actions directly, 64 common tail draws, mean of all five Q heads",
        bounded_search="diagnostic clipping of candidate arm components to successful training demonstration 0.5th and 99.5th marginal percentiles",
        bounds=bounds.cpu().tolist(), horizon=3, proposals=agent.cfg.num_samples, elites=agent.cfg.num_elites, rows=rows), indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
