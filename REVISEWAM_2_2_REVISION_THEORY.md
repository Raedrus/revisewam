# ReviseWAM 2.2 research proposal

## When should a new observation change an earlier action?

**14 December 2026 · Proposed mechanism and falsification plan · No change to the released system**

A new rack exposes a placement problem. Two holds that look identical to the old hand reader behave differently. The robot learns to distinguish them from the wrist image and finger history. It then rereads pickups it recorded **before the rack existed**. Can anything in the original scene predict which hold a proposed grasp will deliver? If so, would that difference have been large enough to choose a better grasp?

My recommendation is to revise **the conditional distribution of future hand states that the world model predicts for each action**. Learn the missing distinction in a latent representation, store the correction in a small set of new weights, and assess its value in the units of the decision, first-attempt success probability. Keep the old model available unchanged.

The [2.1 design, §§8–10](REVISEWAM_2_1_ARCHITECTURE_DESIGN.md#revision) already specifies retrospective reading, timing of access, a score margin test and competing repairs. The proposed addition is a controlled change to **which future holds are likely**, with a mathematical way to isolate that change from upgrading the scorer. It can explain a useful switch, diagnose an irrelevant representation change, or rule out a strict switch within the model.

## 1. What the robot learns

| Object | What changes | Permitted evidence |
|---|---|---|
| Representation | A new reader $e=R_+(h)$ adds four coordinates beside the immutable $c=R_0(h)$. | Independent placement practice B. The reader itself sees only the hand sensors $h$. |
| Placement model | Learn how the extra evidence affects opening, clear withdrawal and conditional seating on visible fixtures. | B only, with qualified sensor events and a new, permitted sensor-only source of seat labels. |
| Archive | Append a versioned interpretation of each eligible old arrival. Retain raw sensors and the old code. | Sealed rack-free pickup archive A and the frozen reader. No new upstream fit trials for RQ1. |
| Forecast weights | Fit a restricted forecast and a small residual that changes its probabilities using the current scene. | A only. No fixture features, placement scores, outcome gradients or B labels. |
| Action choice | Compare consequences of supported skills and their arguments using one shared decision rule. | Observations available at the decision, candidate action, public goal and predicted effects. |

The first experiment freezes GRASP, CARRY, PLACE, their motor interfaces, the router weights, physics, guards and action budget. A change in predicted consequences can change a choice under that same rule. Reserve changes to the router or motor weights for a separate competition. The raw archive is permanent evidence. A new interpretation can be discarded without undoing the original training.

**Boundary and present dependency.** The [active training restrictions](reports/revision-v21-20261214/TRAINING_BOUNDARY.md) exclude simulator verdicts and measurements, inspector-trained reviewer predictions, assessment records and post-hoc grades from adjustments. Preserve all existing reviewers as frozen comparisons. Require an independently qualified, permitted RGB-only route for seating feedback before fitting or selecting a seating repair. If that route is unavailable, record insufficient evidence. Opening and withdrawal alone cannot authorize a seating claim. Never use simulator scores to fit, select, calibrate or promote a model. Isolate them until predictions and decisions have been locked for external scoring or ruling out a proposed explanation.

## 2. The proposed update

**Discover the distinction on B.** Compare a strong old-code scorer and fixture refit against a nested hand extension using the [2.1 discovery procedure](training/revision_v21/discovery.py). Use held-out parent groups, signed Brier differences, masked [conditional events](training/revision_v21/fit_place.py) and matched placement contrasts. Retain negative results. Freeze the reader before opening A. Export only its hand mapping and preprocessing via [the relabeling boundary](training/revision_v21/relabel.py). Verify the old four coordinates bit for bit.

**Build two forecasts on A.** At decision $t$, let $a$ be one supported option, such as GRASP with offset and height. $U_t$ includes the public goal, old forecasts and allowed old summaries. $X_t$ adds the causal sensor evidence available to the new branch. At reset this excludes the actual lift and arrival. At lift it excludes the actual arrival. For each candidate, keep the same old predicted arrival code $\hat c_a$, frozen placement summary, and probability $s_a$ of reaching an eligible placement entry. Charge transport failure once.

For a small first test, discretize the new continuous code using a common dictionary of observed A-fit medoids $e_j$. Fit scaling, medoids and support inside training folds. Use the same supported indices for both forecasts, based only on their shared inputs. Check that the old and new code combinations have coverage in both domains at the sealed comparison stage. Never return B support information to A training. Unsupported pairs give no revision authority. Log the frequency and cost of these cases.

* The **restricted forecast** $p^-_j$ predicts the new hold category from $(U_t,a)$, conditional on valid entry. It can learn that a particular command usually gives a particular hold.
* The **full forecast** $p^+_j$ uses the same prior and adds scene-dependent evidence. For a learned residual $f_\theta$, define

$$
p^+_j =
\frac{p^-_j\exp f_{\theta,j}(X_t,U_t,a)}
     {\sum_k p^-_k\exp f_{\theta,k}(X_t,U_t,a)} .
$$

Initialize $f$ at zero. Fit the restricted predictor first. Train the residual against the observed arrival category $J$ using cross-entropy $-\log p^+_J$ with out-of-fold prior predictions, grouped by parent. Use strictly positive probabilities on the common support. A zero residual recovers the restricted model exactly. Train on executed actions only. Keep known failures in transport accounting and unknown measurements explicitly missing. Check same-command variation, held-out log loss, calibration and matched differences across actions. Compare an equally sized residual fed only $U_t,a$ to separate additional capacity from additional evidence.

This is a small distributional alternative to the [2.1 point forecast](training/revision_v21/forecast.py). Start with two or four medoids selected by a fit-only rule fixed before challenges. Check the information lost by quantization against the continuous reader. If old-code uncertainty is material, integrate over identical weighted old-code scenarios in both arms, using conditional probabilities within each scenario. Never sample the two codes independently by default.

## 3. How much can that revision change a decision?

At planning time only, evaluate the same upgraded placement model for each supported hold,

$$
q_{aj}=P(O\mid \hat c_a,e_j,V,f_{P,a})\,
       P(W\mid O,\ldots)\,P(S\mid O,W,\ldots).
$$

Here $V$ comes from visible fixture evidence. $O,W,S$ mean confirmed opening, clear withdrawal and seating. The formula applies at entry. Use only remaining factors after an event has already occurred. The two forecasts share the exact same $q$, entry probability, candidate mask, continuation rule and costs. For the primary success comparison set risk and cost penalties to zero, as in the [2.1 planner](training/revision_v21/planner.py).

$$
Q^\pm_t(a)=s_a\sum_j p^\pm_j q_{aj},
\qquad
\boxed{\Delta_t(a)=s_a\sum_j (p^+_j-p^-_j)\,(q_{aj}-\bar q_a)}
\qquad
\bar q_a=\sum_j p^-_j q_{aj}.
$$

**Interpretation.** A forecast helps an action when it moves probability toward holds that work better on the visible fixture. The same forecast can hurt that action on a different rack. It can also change substantially while moving no probability in a useful direction.

**Derivation.** Both probability vectors sum to one, so the subtracted mean cancels and $\Delta=Q^+-Q^-$. Any additive score term common to all holds for that action cancels too. Equivalently, for $w_j=p^+_j/p^-_j$,

$$
\Delta_t(a)=s_a\,\operatorname{Cov}_{p^-}(w,q_a).
$$

The covariance separates three failure modes. The new sensor evidence may leave the forecast unchanged. The rack may respond identically to every likely hold. Or the evidence may redistribute probability among holds in a way unrelated to their consequences. Inspect the signed contribution of each hold, with the forecast and scorer sealed. Do not optimize A using these contributions.

**Which action changes?** Let $i$ win under the restricted forecast and let $m_a=Q^-(i)-Q^-(a)$. The predicted advantage of switching from $i$ to $a$ under the full model is

$$
G_t(a;i)=\Delta_t(a)-\Delta_t(i)-m_a.
$$

The best predicted gain is $\max_a G_t(a;i)\ge0$ because staying with $i$ is allowed. A common shift across actions has no value for this choice. Use the registered tie rule. The restricted forecast already uses the new reader and scorer. It is **a scientific control distinct from the actual parent KEEP**. Report both comparisons. A win over a weak restricted model alone proves little.

### A bound that can rule out an early switch

Define $D_a=\tfrac12\sum_j|p^+_j-p^-_j|$ and $L_a=\max_j q_{aj}-\min_j q_{aj}$. The forecast moves $D_a$ probability mass, and each unit can change conditional success by at most $L_a$. Thus

$$
|\Delta_t(a)|\le B_a=s_a L_a D_a,
\qquad
\max_a G_t(a;i)\le
\max\left(0,\max_{a\ne i}(B_a+B_i-m_a)\right).
$$

To prove the first inequality, split $p^+-p^-$ into positive and negative parts. Each sums in magnitude to $D_a$. Place one part at the highest conditional score and the other at the lowest. The second inequality follows by subtraction. With multiple shared scenarios, sum the mass-weighted bounds before comparing actions.

If $B_a+B_i<m_a$ for every rival, this revision cannot change the winner on this menu. Equality allows ties. This is conditional on the frozen models and their support. It gives no guarantee of physical correctness, and it says nothing about other repairs. A positive bound merely leaves a switch possible. For example, if the full predictions have simultaneous errors bounded by $\epsilon_a$ against the true success probabilities under the same continuation, the true improvement for a chosen challenger is at least $G_t(a;i)-\epsilon_a-\epsilon_i$. We have no such empirical error guarantee. Fresh executions are essential.

### How much information can the earlier decision use?

There is a stronger link between the forecast training loss and the decision. Consider a fixed menu with at least two supported actions. Define the greatest predicted benefit $G^*=\max_a G_t(a;i)$, and let $m$ be the smallest margin over distinct rivals. For this observation, set

$
H=\sum_a s_a^2 L_a^2\,D_{\rm KL}(p_a^+\Vert p_a^-)
$

using natural logarithms. Then

$
\boxed{G^*\le (\sqrt H-m)_+},
\qquad
\boxed{\mathbb E[G^*]\le \min\left(1,\sqrt{\mathbb E H},\frac{\mathbb E H}{4m_0}\right)}
$

where $(x)_+=\max(0,x)$. The last term requires $m\ge m_0>0$ throughout the population under study. Drop that term when ties or arbitrarily small margins are possible.

**Proof.** [Pinsker's inequality](https://people.csail.mit.edu/madry/6.883-Spring18/files/lecture_10.pdf#page=3) gives $2D_a^2\le D_{\rm KL}(p_a^+\Vert p_a^-)$. For each rival, $(B_a+B_i)^2\le2(B_a^2+B_i^2)\le H$. Apply the margin bound above. Taking expectations uses concavity of the square root and the elementary inequality $(x-m_0)_+\le x^2/(4m_0)$ for $x\ge0$.

**When this speaks to learning.** Suppose both forecasts are the true nested conditional distributions of $J$ among eligible entries under an assigned action, $s_a$ is the true conditional entry probability given the full prefix, and $L_a\le\bar L_a$ uniformly. Write $E_a$ for entry under that action. Then

$
\mathbb E H \le \sum_a \bar L_a^2\,P(E_a)\,
I(J_a;X_t\mid U_t,E_a=1).
$

Indeed $s_a^2\le s_a$, weighting by $s_a$ changes the start average into entry probability times the entry average, and the expected conditional KL there equals the extra information in the scene. It also equals the population reduction in optimal log loss. This ties together entry reliability, sensitivity of the fixture, predictability of the new distinction and the old action margin. A highly visible difference after lift may carry zero decision value before grasp.

For learned models the first two bounds concern their **predicted** gains. Empirical cross-entropy improvement can be negative. It is neither an upper bound on mutual information nor a physical safety certificate. The information interpretation also requires matched action coverage and valid handling of missing observations. Never discard a repair solely because a noisy estimate of information is small.

### Two worked examples

Suppose the robot always reaches placement, and two future holds have conditional success probabilities 0.20 and 0.80. These numbers are illustrative.

| Grasp | Restricted hold probabilities | Full hold probabilities | Restricted success | Full success | Change |
|---|---|---|---:|---:|---:|
| +12 mm | (0.40, 0.60) | (0.60, 0.40) | 0.56 | 0.44 | −0.12 |
| 0 mm | (0.50, 0.50) | (0.30, 0.70) | 0.50 | 0.62 | +0.12 |

The new evidence moves the relative score by 0.24. After paying the old margin of 0.06, the predicted benefit is **0.18**. The correct comparison under the revised model is 0.62 versus 0.44. The robot must still execute its chosen offset and height through the learned actor.

Now take three holds with scores $(0.2,0.5,0.8)$. Change their probabilities from $(0.25,0.50,0.25)$ to $(0.45,0.10,0.45)$. Fully 40% of the mass moves. Expected success stays at 0.50. A large latent change can be irrelevant even when the fixture cares about the distinction.

## 4. How the system decides what to revise

1. **Detect and freeze.** Use [signed sensor discrepancies](training/revision_v21/monitor.py) and a separate missingness channel. Record the hypothesis before any repairs are evaluated. Fork from one immutable pre-alarm snapshot. No hidden shift name enters the decision.
2. **Compete.** Give KEEP, SCORE, FIXTURE, FORECAST, DYNAMICS and EXTEND the same declared evidence permissions and charged budgets. SCORE changes interpretation of existing information. FORECAST revises predictions of existing coordinates. EXTEND proposes the new reader and distribution update. Preserve simpler repairs when sufficient. Include unchanged behavior on clean streams. Test ROUTER and POLICY separately under the 2.1 C2 rules.
3. **Locate the first useful choice.** Compare enabling the extra scene information at reset against delaying it until lift, then lift against arrival or disabled. All arms get identical subsequent permissions. A lift-only gain can change a remaining legal choice. It cannot change a completed grasp. At a node with only one admissible continuation, record diagnostic information only. Use a common continuation for the mathematical comparison. Measure the entire executed policy separately when later decisions can also change.
4. **Select and verify.** On disjoint sensor-only SELECT starts demand a positive lower bound on new-condition gains, an acceptable upper bound on protected losses, adequate coverage and budget compliance. Use [registered admission](training/revision_v21/admission.py) only under its independent binary parent assumptions. Charge extra arms and timing tests to the error budget. Resolve eligibility and ties by the [2.1 rules](REVISEWAM_2_1_ARCHITECTURE_DESIGN.md#autonomy). Evaluate one sealed challenger once on fresh VERIFY. Commit its compatible bundle or retain the parent. No second-place retry.
5. **Audit RQ3 independently.** On a separate cohort, execute alternative repairs to measure foregone gain, false repairs on clean streams, lost old wins, delay, coverage and cost. Score the proposed diagnosis separately. Two repairs may both work, leaving the cause ambiguous. A person choosing EXTEND demonstrates a researcher intervention. Autonomous revision requires the system to select or reject it while blind to the cause.

This is one world model with two timescales. During a trial, the shared belief and action-conditioned consequences drive the [skill dispatcher](training/revision_v21/route_control.py). Between trials, the revision procedure tests changes to that model. The formula above covers a handoff within a fixed continuation. Whole-task routing still requires supported alternatives, a learned successor model and the usual value backup. The formula alone cannot establish RQ2.

## 5. The smallest decisive experiment

**Current status.** On the [32-menu 2.1 contrast](reports/revision-v21-20261214/CONTRAST.md), the centered grasp already achieved every available win. The [seven-grasp repair study](reports/revision-v21-repair-20261214/README.md) measured arrival and pre-opening errors, with neither candidate promoted. Those assessments are closed. Neither can demonstrate a new seating benefit. M2 remains partial.

| Order | Test and stop condition |
|---|---|
| 0 · Execution | Preserve the requested next live run. First establish a compatible trained selector. Log its observation digest, candidates, scores, selected offset and height before motion. Dispatch that exact pair to learned GRASP. Verify requested, guarded and applied commands in the same run. Retain failure. No forced +12 mm. This tests wiring only. |
| 1 · Opportunity | On a separate development family disjoint from the later unseen constraint, with fixed actors and permitted feedback, establish repeated changes in the best reachable action across contexts, including a comparison with the strongest constant. Ensure some comparisons vary height. Check that the new fixture leaves pickup dynamics matched. Stop the early-choice claim if no useful alternative exists. |
| 2 · Discovery | Before revealing the new placement constraint, seal a compatible A archive and original model. Use independent prepared B holds under the new constraint. Test pickup interference separately, without feeding those checks into A. Require added held-out information over flexible old-code and fixture repairs. Rule out opening or withdrawal alone explaining the gain. Stop on missing coverage or unqualified feedback. |
| 3 · Forecast | Reinterpret A once per sealed reader. Test forecasts within command and across matched commands. Compare the new distribution against the 2.1 continuous point forecast, restricted forecast, command mean, nearest-neighbor memory, width-matched old-code model and grouped shuffled correspondence. Preserve repeats within parents. Reject the new mechanism if generic or simpler predictors explain it. |
| 4 · Decision | Use identical legal candidates and fresh paired starts. Compare the full update, restricted update, delayed access, actual KEEP, true no-reread control, best simpler repair and equally informed direct action predictor. Also compare predicted dynamics with endpoint-only and action-blind controls for RQ2. Count all attempts, including failures and abstentions. Log changed actions, rescued failures, lost wins and paired net seats. |
| 5 · Autonomy | Run the blind competition above on clean, forecast, score/fixture and representation shifts with independent verification and protected starts. Keep confirmation sealed. |

For genuine no-reread, the new reader is available only when the corresponding hand is observed. The restricted model rereads the same archive as the full model. Beating the first tests the value of reconstructing a target. Beating the second tests the value of scene information beyond command and old forecasts. If the original point forecast matches the distributional arm, retain the simpler approach and narrow the method claim.

Pre-register the effect size, tolerable lost wins, independent parent count, multiplicity handling, budget and unknown-outcome rule before each comparison. Separate development, fit, challenge, SELECT, VERIFY and external audit at the parent level. No test row becomes practice. In the clean retrospective comparison, charge every B preparation and evaluation, including failures. Require zero new upstream **fit** attempts after the constraint is revealed.

## 6. What could be original

| Closest prior mechanism | What it already establishes | Question for ReviseWAM |
|---|---|---|
| [Successor features](https://arxiv.org/pdf/1606.05312) and [forward–backward representations](https://arxiv.org/pdf/2103.07945) | Separate expected future features or occupancy from how future outcomes are valued. | Can an added downstream distinction discovered after sealing the pickup data be reconstructed and assigned to an earlier choice? |
| [Discovery of Useful Questions as Auxiliary Tasks](https://proceedings.neurips.cc/paper_files/paper/2019/file/10ff0b5e85e5b85cc3095d431d8c08b4-Paper.pdf) and [CSR](https://openreview.net/pdf?id=bMvqccRmKD) | Learn predictive questions through meta-gradients, or use forward prediction error to decide when to expand a causal representation. | Can a downstream-only reader teach a new prediction through archived sensors while keeping placement gradients out of pickup training? |
| [COG](https://proceedings.mlr.press/v155/singh21a/singh21a.pdf) and [Hindsight Credit Assignment](https://arxiv.org/pdf/1912.02503) | Connect old experience to later task data via offline value backups, or use hindsight action probabilities for credit assignment. | Can we compare two forecasts of the same future hold given a fixed action, with no placement labels on the archived pickups? |
| [Prioritized memory access](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/) and [value equivalence](https://papers.nips.cc/paper/2020/file/3bb585ea00014b0e3ebe4c6dd165a358-Paper.pdf) | Evaluate replay by expected policy improvement, or compare models through their Bellman updates. | Can the system isolate a particular representation change, predict where it should matter, and reject it in favor of a cheaper sufficient repair on blind streams? |

The covariance identity, exponential reweighting, total-variation bound and action margin are standard mathematics. The candidate contribution is a **testable revision procedure** that reconstructs a newly discovered target from pre-existing evidence, isolates its incremental effect on decisions, and verifies when to deploy it against other explanations. The literature check is targeted. A priority claim would require a broader search and the experiments above. SIGReg or SADL, if tested, would be controlled representation-learning variants.

<details>
<summary>Reproduce the algebra check with Python 3</summary>

On 10,000 synthetic four-action menus, 1,991 changed winners. The strict bound ruled out a switch on 1,974 menus, with zero false exclusions. The maximum absolute discrepancy between the direct and covariance calculations was below $4\times10^{-16}$. All menus also passed the pointwise KL bound and the positive-margin inequality. These are synthetic arithmetic checks. No robot data, trained checkpoint or simulator was used.

```python
from random import Random
from math import exp, log, sqrt
rng = Random(2214)
def norm(x):
    s = sum(x)
    return [v / s for v in x]
def audit(s, p, h, q):
    b = sum(x*y for x,y in zip(p,q))
    c = sum(x*y for x,y in zip(h,q))
    d = s*sum(x*(y/x-1)*(v-b) for x,y,v in zip(p,h,q))
    radius = s*(max(q)-min(q))*sum(abs(x-y) for x,y in zip(p,h))/2
    err = abs(s*(c-b)-d)
    assert err < 1e-13 and abs(d) <= radius+1e-13
    kl = sum(y*log(y/x) for x,y in zip(p,h))
    return s*b, s*c, radius, err, (s*(max(q)-min(q)))**2*kl
print(audit(1,[.4,.6],[.6,.4],[.2,.8]),audit(1,[.5,.5],[.3,.7],[.2,.8]))
print(audit(1,[.25,.5,.25],[.45,.1,.45],[.2,.5,.8]))
peak = switches = excluded = 0
for _ in range(10000):
    arms, H = [], 0.0
    for a in range(4):
        n = rng.randint(2,8)
        p = norm([rng.random()+.001 for j in range(n)])
        h = norm([v*exp(rng.uniform(-2,2)) for v in p])
        b,c,r,err,term = audit(rng.random(),p,h,[rng.random() for j in range(n)])
        H += term
        arms.append((b,c,r))
        peak = max(peak,err)
    i = max(range(4),key=lambda j:arms[j][0])
    k = max(range(4),key=lambda j:arms[j][1])
    b,c,r = arms[i]
    safe = all(a==i or b-u>r+t for a,(u,v,t) in enumerate(arms))
    assert not safe or i==k
    margin = min(b-u for a,(u,v,t) in enumerate(arms) if a!=i)
    gain = arms[k][1]-c
    assert gain <= max(0, sqrt(max(0,H))-margin)+1e-13
    assert margin == 0 or gain <= H/(4*margin)+1e-13
    switches += i!=k
    excluded += safe
print(peak,switches,excluded)
```

</details>
