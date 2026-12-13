"""Process-local, teacher queries for already eligible crosses.

IDs are source-qualified metadata and never enter either neural network. The
caller owns partition and support checks. Targets are synthetic, raw logits.
"""
import torch
from torch import Tensor

from .registry import Teacher, tensor_hash


class TeacherCache:
    """Count successful queries, hits and misses (distinct evaluated rows)."""

    def __init__(self, teacher: Teacher):
        self.teacher = teacher
        self._entries = {}
        self.hits = self.misses = 0

    @property
    def queries(self):
        return self.hits + self.misses

    @torch.no_grad()
    def query(self, pickup_id: str, nest_id: str, wrist: Tensor, fingers: Tensor,
              nest: Tensor, transform: str) -> tuple[Tensor, Tensor]:
        """Return detached copies of code [1,4] and pre-sigmoid logit [1].

        Supply the exact transform version and augmentation seed (if used).
        Rebinding to another verified teacher changes the cache namespace.
        Mutating a sealed teacher in place is an integrity error, even on hits.
        """
        return self.query_many([pickup_id], [nest_id], wrist, fingers, nest, transform)

    @torch.no_grad()
    def query_many(self, pickup_ids: list[str], nest_ids: list[str], wrist: Tensor,
                   fingers: Tensor, nest: Tensor, transform: str) -> tuple[Tensor, Tensor]:
        """Batch query in caller order, evaluating each unique missing key once.

        Each row uses the same declared transformation. Hits include repeated
        rows in the same batch. Failed input checks leave counters unchanged.
        """
        size = len(pickup_ids)
        if (not size or len(nest_ids) != size or isinstance(pickup_ids, str)
                or isinstance(nest_ids, str)
                or not all(isinstance(s, str) and s.strip() for s in (*pickup_ids, *nest_ids, transform))):
            raise ValueError("Missing or inconsistent pickup, nest or transform identity")
        teacher = self.teacher
        teacher.assert_frozen()
        device = next(teacher.reader.parameters()).device
        for name, value, shape in (("wrist", wrist, (size, 3, 128, 128)),
                                   ("fingers", fingers, (size, 4, 3)),
                                   ("nest", nest, (size, 3, 128, 128))):
            if (not isinstance(value, Tensor) or value.dtype != torch.float32
                    or value.device != device or value.shape != shape or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid {name} tensor")
            if name != "fingers" and (value.min() < 0 or value.max() > 1):
                raise ValueError(f"{name} RGB outside [0,1]")
        prefix = (teacher.digest, device, transform)
        # Transfer each input batch only once for content hashing.
        hands, histories, crops = (x.detach().cpu() for x in (wrist, fingers, nest))
        keys, missing = [], {}
        for i in range(size):
            key = (*prefix, pickup_ids[i], nest_ids[i], tensor_hash(hands[i]),
                   tensor_hash(histories[i]), tensor_hash(crops[i]))
            keys.append(key)
            if key not in self._entries:
                missing.setdefault(key, i)
        if missing:
            indices = list(missing.values())
            with torch.autocast(device.type, enabled=False):
                code = teacher.reader(wrist[indices], fingers[indices])
                logit = teacher.head(code, nest[indices])
            if (code.shape != (len(missing), 4) or logit.shape != (len(missing),)
                    or not torch.isfinite(code).all() or not torch.isfinite(logit).all()):
                raise ValueError("Invalid teacher code or logit")
            self._entries.update(zip(missing, zip(code.detach(), logit.detach())))
        self.misses += len(missing)
        self.hits += size - len(missing)
        codes, logits = zip(*(self._entries[key] for key in keys))
        return torch.stack(codes), torch.stack(logits)
