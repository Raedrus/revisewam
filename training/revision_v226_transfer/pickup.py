"""A worker. Receives only a hand transform, pickup evidence and grouping for the host split."""

from multiprocessing.connection import Connection
import sys
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial
from training.revision_v22.archive import medoids
from training.revision_v226_release.worker import guard
from .forecast import Standard, NAMES, SEEDS, learn, forecast
from .reader import decode_hand, HAND, widths, nbytes

HAND_SIZE = sum(int(np.prod(z)) for z in HAND)
ROW = 12288 + 6 + 3 * 5 * 12
MENU = 12288 + 7 * 6 + 3 * 5 * 7 * 12


def hand_arrays(buf, rows):
    check(len(buf) == rows * HAND_SIZE * 4, "Only measured hand packets admitted")
    x = np.frombuffer(buf, "<f4").reshape(rows, HAND_SIZE)
    check(np.isfinite(x).all(), "Invalid arrival")
    return tuple(
        v.reshape(rows, *z)
        for v, z in zip(np.split(x, [3 * 128 * 128, 3 * 128 * 128 + 20], axis=1), HAND, strict=True)
    )


def group_indices(msg, n, k):
    check(len(msg) == n, "Wrong group mask length")
    group = np.frombuffer(msg, np.uint8)
    check(np.array_equal(np.bincount(group), np.full(k, n // k)), "Missing group")
    return torch.tensor(group, dtype=torch.long)


def support(codes, owners):
    scale = codes.std(dim=0, unbiased=False).clamp_min(0.01)
    idx, labels = medoids(codes / scale, 4)
    distinct = [len(owners[labels == k].unique()) for k in range(4)]
    return dict(
        scale=scale.tolist(),
        centres=codes[idx].tolist(),
        indices=idx.tolist(),
        count=torch.bincount(labels, minlength=4).tolist(),
        parents=distinct,
        eligible=min(distinct) >= 2,
    )


def targets(h, info):
    scale = torch.tensor(info["scale"])
    centres = torch.tensor(info["centres"])
    cell = torch.cdist(
        h / scale, centres / scale, compute_mode="donot_use_mm_for_euclid_dist"
    ).argmin(-1)
    return cell if info["eligible"] else None


def decode_fit(raw):
    check(len(raw) == 28 * ROW * 4, "Unexpected fit feature")
    v = np.frombuffer(raw, "<f4").reshape(28, ROW)
    check(np.isfinite(v).all(), "Bad features")
    return v[:, :12288], v[:, 12288:12294], v[:, 12294:].reshape(28, 3, 5, 12)


def decode_starts(raw):
    check(len(raw) == 42 * MENU * 4, "All seven intents required")
    x = np.frombuffer(raw, "<f4").reshape(42, MENU)
    check(np.isfinite(x).all(), "Bad start")
    return (
        np.repeat(x[:, :12288], 7, axis=0),
        x[:, 12288:12330].reshape(-1, 6),
        x[:, 12330:].reshape(42, 3, 5, 7, 12).transpose(0, 3, 1, 2, 4).reshape(-1, 3, 5, 12),
    )


def train(packets):
    raw, basis, groups, fit, owners, prefix, arrived = packets
    reader = decode_hand(raw)
    old = group_indices(groups, 42, 3)
    grp = group_indices(owners, 28, 4)
    check(len(arrived) == 28 and set(arrived) <= {0, 1}, "Invalid transport mask")
    ok = np.frombuffer(arrived, np.uint8).astype(bool)
    selected = group_indices(owners, 28, 4)[ok]
    info = support(torch.tensor(reader(hand_arrays(basis, 42)), dtype=torch.float32), old)
    hand = torch.tensor(reader(hand_arrays(fit, 28))[ok], dtype=torch.float32)
    cells = targets(hand, info)
    mean = hand.mean(0)
    std = hand.std(0, unbiased=False).clamp_min(0.01)
    z = (hand - mean) / std
    views = tuple(t[ok] for t in decode_fit(prefix))
    normal = Standard.fit(*views)
    x = normal.apply(*views)
    train_counts = [int((grp == g).sum()) for g in range(4)]
    survival = float((ok.sum() + 0.5) / (len(ok) + 1))
    report = dict(
        inputs=[digest(p) for p in packets],
        basis=info,
        cells=None if cells is None else torch.bincount(cells, minlength=4).tolist(),
        assigned=train_counts,
        admitted=[int((selected == g).sum()) for g in range(4)],
        transport=survival,
        standard=digest(
            b"".join(
                v.tobytes()
                for v in (
                    *normal.eye.means,
                    *normal.eye.basis,
                    normal.mean,
                    normal.slope,
                    mean.numpy(),
                    std.numpy(),
                )
            )
        ),
    )
    check(np.all(ok), "Non-unanimous transport needs its registered conditional rule")
    models = []
    report["seeds"] = []
    for i, seed in enumerate(SEEDS):
        model, trace = learn(x, z, cells, selected, i)
        models.append(model)
        report["seeds"].append(dict(seed=seed, trace=trace))
    return report, (normal, models, mean.numpy(), std.numpy())


def infer(models, raw, discrete):
    normal, members, mu, std = models
    x = normal.apply(*decode_starts(raw))
    f = np.stack([forecast(m, x, k) for k, m in enumerate(members)])
    f[..., 4:] = mu + f[..., 4:] * std
    if not discrete:
        f[..., :4] = 0.0
    return f.reshape(3, len(NAMES), 42, 7, 8)


def warm():
    # Force lazy optimizer imports using disposable data before the sensor port opens.
    torch.set_num_threads(1)
    t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([t], foreach=False)
    t.sum().backward()
    torch.nn.utils.clip_grad_norm_([t], 1.0, error_if_nonfinite=True)
    opt.step()
    torch.manual_seed(0)


def serve(fd):
    channel = Connection(fd)
    warm()
    # Deny all I/O while the isolated worker owns any inputs. PyTorch cleans
    # its import-time temporary directory once the pipe closes at process exit.
    sys.addaudithook(lambda event, args: None if channel.closed else guard(event, args))
    try:
        communicate(channel)
    finally:
        channel.close()


def communicate(channel):
    channel.send_bytes(b"READY")
    packets = [
        channel.recv_bytes(length)
        for length in (
            nbytes(widths(HAND)),
            42 * 4 * HAND_SIZE,
            42,
            28 * 4 * HAND_SIZE,
            28,
            28 * 4 * ROW,
            28,
        )
    ]
    log, fits = train(packets)
    channel.send_bytes(serial(log))
    raw = channel.recv_bytes(42 * MENU * 4)
    out = infer(fits, raw, log["basis"]["eligible"])
    channel.send_bytes(bytes.fromhex(digest(raw)) + out.tobytes())


if __name__ == "__main__":
    serve(int(sys.argv[1]))
