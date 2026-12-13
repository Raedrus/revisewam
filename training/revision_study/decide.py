"""Start-only development scoring. No simulator or historical decision issuer."""
import torch

from .contracts import Start, COMMANDS, command, check


def rank(commands, transport, logits):
    if len(commands) != 3 or set(commands) != set(COMMANDS):
        raise ValueError("Exactly one of each public command required")
    check(transport, (3,), unit=True)
    check(logits, (3,))
    order = [list(commands).index(mm) for mm in COMMANDS]
    seat = logits[order].sigmoid()
    scores = {"seat": seat, "weighted": seat * transport[order]}
    return {"commands_mm": list(COMMANDS), "logits": logits[order].tolist(),
            "transport": transport[order].tolist(),
            **{k: v.tolist() for k, v in scores.items()},
            "choices": {k: COMMANDS[int(v.argmax())] for k, v in scores.items()}}


@torch.no_grad()
def score(start: Start, student, teacher, arm, commands=COMMANDS):
    if arm not in ("structured", "direct", "direct_aux") or student.training:
        raise ValueError("Expected a declared evaluation arm in eval mode")
    teacher.assert_frozen()
    device = next(student.parameters()).device
    ws, wr, q, tip, goal, nest = (t.to(device).expand(3, *t.shape) for t in
        (start.ws_pickup, start.wr_start, start.q_start, start.tip_start, start.carry_goal, start.nest_crop))
    cmd = torch.stack([command(mm) for mm in commands]).to(device)
    z = teacher.base.encode_start(ws, wr, q, tip)
    base = teacher.base.rollout(z, cmd, goal)
    args = (ws, wr, q, z, base["z_lift"], cmd, goal)
    if arm == "structured":
        logits = teacher.head(student(*args)["c_arr_hat"], nest)
    else:
        logits = student(*args, nest)["logit"].flatten()
    p = base["logit_lift"].sigmoid() * base["logit_arr"].sigmoid()
    return rank(commands, p.flatten(), logits)
