"""Versioned one-choice commissioning fit. Only old rack-free A-fit sensor prefixes."""
import io
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from training.revision_v2.feedback import lift_ok
from training.revision_v2.replay import camera
from training.revision_v2.features import dino, patches
from training.revision_v2.sensors import resize
from .contracts import (HERE, OUT, REPORT, FIT_PLAN, PANEL, check, load, publish,
                        digest, hashes, publish_once)
from .roles import fit_sources, lineage
from .decision import matrix, lift_scores

LOCK = REPORT/'wiring-fit-lock.json'
MODEL = OUT/'lift-selector.npz'


def enrollment():
    rows = fit_sources()
    return rows, dict(actor=lineage(), sources=hashes([FIT_PLAN, *(HERE/k for k in (
        '__init__.py','fit.py','roles.py','contracts.py','decision.py'))]),
        records=[dict(slot=p.name, parent=g, seal=h) for p,g,_,h in rows])


def observe(row):
    p, group, action, _ = row
    with np.load(p/'motion.npz', allow_pickle=False) as m:
        # The executed GRASP commands end at finish, timeout, or veto. Do not
        # interpret any later errors in CARRY as negative pickup supervision.
        q = m['q']
        t = load(p/'outcome.json')['boundaries'].get('lift')
        if t is None:
            check(load(p/'outcome.json')['status'] in ('timeout_lift','abort_lift','abort_limit_lift'),
                  "Censored lift requires separate registration")
        else:
            check(0<t<len(q) and np.all(m['stage'][:t]==0), "Noncausal lift")
        lifted = bool(t and lift_ok(q[t]))
    rgb = np.stack([resize(camera(p/'start-workspace.png'),(260,260,620,620)),
                    resize(camera(p/'start-wrist.png'),(192,288,1088,864))])
    return rgb, action, lifted, group


def extract(rows):
    import torch
    net = dino()
    torch.set_float32_matmul_precision("highest")
    result = [observe(row) for row in rows]
    rgb, actions, labels, parents = zip(*result,strict=True)
    features = np.stack([patches(net,pair).mean((-1,-2)).flatten().cpu().numpy() for pair in rgb])
    return features.astype(np.float64), actions, np.asarray(labels, float), np.array(parents)


def fit(x, actions, y):
    check(len(x)==len(actions)==len(y) and set(y)=={0.,1.}, "Need both observed outcomes")
    mean = x.mean(0)
    rms = np.sqrt(np.square(x-mean).sum()/len(x))
    check(np.isfinite(rms) and rms>0, "Collapsed sensor inputs")
    a = matrix(x, actions, mean, rms)
    def objective(w):
        z = a@w
        loss = (np.logaddexp(0,z)-y*z).sum()+.5*w[1:]@w[1:]
        grad = a.T@(expit(z)-y)
        grad[1:] += w[1:]
        return loss, grad
    res = minimize(objective, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter":400, "gtol":1e-9, "ftol":1e-13})
    check(res.success and np.max(abs(res.jac))<1e-4, "No converged fit")
    return dict(mean=mean, rms=rms, weights=res.x)


def run():
    rows, record = enrollment()
    publish_once(LOCK,record)
    print('Source and actor checks passed',len(rows),flush=True)
    x,actions,y,g = extract(rows)
    folds = []
    pred = np.zeros_like(y)
    base = np.zeros_like(y)
    for group in sorted(set(g)):
        test = g==group
        training = [a for i,a in enumerate(actions) if not test[i]]
        if np.unique(y[~test]).size==1:
            # Leave the rare all-one training fold visible as a constant.
            pred[test]=(y[~test].sum()+1)/(len(training)+2)
            constant=True
        else:
            mdl = fit(x[~test], training, y[~test])
            for i in np.flatnonzero(test):
                pred[i]=lift_scores(mdl,x[i])[PANEL.index(actions[i])]
            constant=False
        for i in np.flatnonzero(test):
            cells=[y[k] for k in np.flatnonzero(~test) if actions[k]==actions[i]]
            base[i]=(sum(cells)+1)/(len(cells)+2)
        folds.append(dict(parent=group,n=int(test.sum()), failures=int(sum(1-y[test])),
                          constant=constant,brier=float(np.mean((pred[test]-y[test])**2))))
    model=fit(x,actions,y)
    all_scores=np.stack([lift_scores(model,row) for row in x])
    winners=np.argmax(all_scores,1)
    spread=np.ptp(all_scores-all_scores[:,1:2],axis=0)
    check(np.max(spread)>1.e-6 and np.isfinite(all_scores).all() and
          (np.ptp(all_scores,axis=1)>1.e-6).all(),"Insensitive lift forecast")
    f=io.BytesIO()
    np.savez(f,**model)
    if not MODEL.exists():
        publish(MODEL,f.getvalue())
    check(digest(MODEL)==digest(f.getvalue()), "Non-reproducible fit")
    report=dict(lock=digest(LOCK), selector=digest(MODEL), actor=load(FIT_PLAN)['actor'],
                scope="M1 lift only. In-fit observations and leave-parent-out diagnostics.",
                n=len(rows), successes=int(y.sum()), folds=folds,
                heldout_brier=np.mean((pred-y)**2).item(), lookup_brier=np.mean((base-y)**2).item(),
                winner_counts=np.bincount(winners,minlength=len(PANEL)).tolist(),
                score_difference_ranges=spread.tolist(), weights=int(model['weights'].size))
    publish_once(REPORT/'wiring-fit.json',report)
    print(report,flush=True)


if __name__=='__main__':
    run()
