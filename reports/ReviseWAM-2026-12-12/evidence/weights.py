"""Check archived base parameters against same-seed initialization without training."""
import torch
from training.world_model.models import BaseWorldModel
from training.fixture_b_zeroshot.diagnose_archived import load_models, verify_archives
from training.world_model.train import set_seed

if __name__ == "__main__":
    verify_archives()
    for seed in (0,1,2):
        bundle, arms = load_models(seed)
        set_seed(seed)
        init=BaseWorldModel().state_dict()
        base=bundle["base_model"]
        state=base.state_dict()
        head,reader,adapter=arms["rvq-v3"]
        sizes={n:sum(p.numel() for p in module.parameters()) for n,module in
               zip(("base","reader","V","Q","G"),(base,reader,head.fixture,head.scorer,adapter))}
        print("seed",seed,"parameters",sizes,"total",sum(sizes.values()))
        for n in ("ws_enc","wr_enc","lift_fuse","arr_fuse","start_fuse","f_grasp","f_carry"):
            keys=[key for key in state if key.startswith(n+".")]
            assert keys
            print(n,len(keys),"state tensors, identical to initialization",all(torch.equal(state[k],init[k]) for k in keys))
