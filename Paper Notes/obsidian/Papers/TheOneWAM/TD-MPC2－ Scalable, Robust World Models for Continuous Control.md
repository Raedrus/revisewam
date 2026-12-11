---
title: "TD-MPC2: Scalable, Robust World Models for Continuous Control"
authors:
  - "Nicklas Hansen"
  - "Hao Su"
  - "Xiaolong Wang"
year: "2024"
venue: "International Conference on Learning Representations"
zotero_key: "MSWN3XVN"
collections:
  - "TheOneWAM"
doi: null
highlights: 0
reading_time: "0m"
status: "reading"
research_context: "TheOneWAM"
keywords: []
abstract: null
---

[[Dashboard|← Dashboard]]

## 论文速览

### 研究背景
Continuous-control agents often need task-specific tuning, while imitation-based generalist agents depend on high-quality demonstrations. TD-MPC2 asks how far model-based reinforcement learning can go with shared settings and replay data ranging from random to expert behavior.

### 研究目标
Can a single decoder-free world-model algorithm remain stable and competitive across continuous control tasks, then improve as model size grows on fixed multi-task replay datasets?

### 研究内容
1. **Learn a latent transition model.** Encode the current observation and predict the encoded next observation given the action. The reward and value losses make the representation useful for control.
2. **Stabilize optimization.** Apply grouped softmax normalization to latent features, use distributional reward and value prediction, and train an ensemble of value functions.
3. **Plan at decision time.** Sample continuous action sequences, score their latent rollouts using predicted rewards and terminal value, then execute one action and replan.

### 主要结论
1. **Online control.** Figure 4 reports stronger aggregate results than the compared baselines across four task domains covering 104 tasks with common hyperparameter settings.
2. **Offline multi-task scaling.** Figure 7 reports improving normalized score with model size up to 317M parameters on the tested fixed datasets. The 80-task replay contains 545M transitions.
3. **Planning and stability.** Figure 9 reports benefits from the combined planner and policy and from normalization in its tested settings.

### 主要洞见
A planner can act on a learned prediction of how consequences change with actions. The latent transition and separate scoring functions make it possible to evaluate candidate actions even when reconstructing the corresponding video would be unnecessary.

## 原文精读

### 分章节总结与分析

#### Abstract
_p.1_
**总结**
The abstract frames TD-MPC2 as a scalable extension of decoder-free latent planning and gives the headline online-control and multi-task counts.

**分析**
Read the 104-task online benchmark and the 80-task offline scaling experiment as separate pieces of evidence.

#### 1 Introduction
_p.1_
**总结**
The authors motivate models that learn continuous control from mixed-quality experience across different tasks and embodiments. They position algorithmic robustness and multi-task modeling as necessary for scaling.

**分析**
The comparisons address learning and scaling on the chosen benchmark workloads. The introduction’s generalist-agent motivation is broader than those evaluations.

#### 2 Background
_p.2_
**总结**
The paper formalizes continuous control as an MDP and distinguishes the infinite-horizon return objective from the finite horizon of MPC.

**分析**
A terminal value estimate provides a place for outcomes beyond the modeled steps. A skill-level plan must define a horizon or value target that reaches far enough to resolve release and withdrawal.

#### 3 TD-MPC2
_p.3_
**总结**
TD-MPC2 retains the idea of trajectory optimization in a decoder-free latent space and changes its optimization and multi-task design.

**分析**
The paper’s innovation is a tested training and architecture recipe. The grasp-ranking comparison should identify which ingredients contribute in the new setting.

##### 3.1 Learning an Implicit World Model
_p.3_
**总结**
Five learned components share a normalized latent representation. The encoder and dynamics use next-observation embedding agreement, the heads learn immediate reward and bootstrapped value, and a stochastic policy prior learns to propose high-value actions.

**分析**
During training the recorded next observation anchors the latent target. At decision time the dynamics supplies imagined next latents. This timing distinction is essential when auditing for post-pickup information leaking into the pre-pickup decision.

##### 3.2 Model Predictive Control with a Policy Prior
_p.4_
**总结**
MPPI evaluates sampled continuous action sequences with predicted rewards and a terminal value. It uses the prior and a shifted previous solution to seed the search and reoptimizes after executing one action.

**分析**
The general idea is to compare actions through predicted consequences. An exact two-candidate comparison preserves that idea and removes sampling variance from the grasp decision.

##### 3.3 Training Generalist TD-MPC2 Agents
_p.5_
**总结**
Learned, normalized task embeddings condition all model components. Zero padding and action masks allow one model to handle differing observation and action dimensions.

**分析**
A visible scene and a goal-pocket token can supply different information. The goal token identifies what to optimize, while scene and robot observations supply evidence about which candidate will work.

#### 4 Experiments
_p.5_
**总结**
The evaluation covers multiple simulators, model-free and model-based baselines, and a separate image-based control comparison.

**分析**
A useful adaptation should hold layout, observations and candidate executions fixed across methods so gains can be attributed to how the alternatives are scored.

##### 4.1 Results
_p.6_
**总结**
The reported results cover stronger aggregate online curves, improvement with model scale on fixed offline replay, encouraging but task-dependent fine-tuning, and ablations of the training and planning choices.

**分析**
The evidence supports scaling within these benchmark distributions. A fair project comparison should report where candidate rankings flip and remain correct on individually held-out tray layouts.

#### 5 Lessons, Opportunities, and Risks
_p.9_
**总结**
The authors discuss robustness, pathways to more general world models, alternative task-completion signals, and risks of reward misspecification and uncontrolled use.

**分析**
Observable success signals are a plausible adaptation. The paper presents them as future opportunities, so their reliability for TheOneWAM must come from its own label and evaluation protocol.

#### 6 Related Work
_p.9_
**总结**
The paper situates its design among stable Q-learning, distributional regression, multi-task agents, imitation-based generalists and prior examples of scaling in RL.

**分析**
The most relevant comparison for TheOneWAM is the contribution of the action-conditioned forecast over an equally informed direct predictor. Benchmarking only against a target-pocket rule answers a different question.

#### Appendix A. Summary of Improvements
_p.16_
**总结**
The authors enumerate architectural, objective, policy, planning and replay changes from the original TD-MPC.

**分析**
This is the most efficient checklist for deciding which changes to inherit. An observation-trained implementation can reuse architecture ideas while specifying its own sensor inputs and targets.

#### Appendix B. Task Visualizations
_p.17_
**总结**
Appendix B illustrates the benchmark task set and contains little explanatory prose.

**分析**
Task illustrations show scene variety. Appendix C is the place to verify what observations and actions the models actually received.

#### Appendix C. Task Domains
_p.18_
**总结**
The appendix lists the evaluated tasks, observation and action dimensions, and benchmark conditions for DMControl, Meta-World, ManiSkill2, and MyoSuite.

**分析**
The ManiSkill2 task dimensions document a different observation regime from the dual-camera grasp experiment. Reusing the algorithm does not establish equivalence between those inputs.

#### Appendix D. Single-task Experimental Results
_p.21_
**总结**
Per-task curves expose variation hidden in domain aggregates. The paper reports high Pick YCB performance at a larger interaction budget and instability on some original TD-MPC runs.

**分析**
Compare results at matched budgets and examine per-layout failures alongside aggregates. Domain-level learning curves cannot explain which pocket or grasp caused an error.

#### Appendix E. Few-shot Experimental Results
_p.24_
**总结**
A 19M-parameter model pretrained on 70 tasks is fine-tuned to ten held-out tasks. The authors initialize each new task embedding from a selected related task and report heterogeneous benefits.

**分析**
Transfer depends on task choice and initialization here. A fresh-layout test of a frozen policy answers a more specific question than adaptation through online fine-tuning.

#### Appendix F. Additional Ablations
_p.25_
**总结**
The authors compare normalized and unnormalized task embeddings and examine how activation choices affect performance and gradient norms.

**分析**
Check normalization and activation with controlled ablations if optimization is unstable. The embedding visualization alone is insufficient to establish meaningful causal factors.

#### Appendix G. Gradient Norm and Training Stability
_p.26_
**总结**
Gradient norm curves on selected DMControl tasks illustrate episodes of exploding gradients in the original TD-MPC and steadier behavior for TD-MPC2.

**分析**
The figure displays one seed per task for readability. Treat it as a diagnostic and compare across seeds when assessing optimization stability in a new model.

#### Appendix H. Implementation Details
_p.26_
**总结**
The appendix provides component sizes, architecture notation, planner settings, optimization settings and implementation details. The default state-based model has about 5.39M parameters.

**分析**
Use Table 8 to reproduce the published baseline. Report the camera encoder’s capacity separately when measuring the size and cost of an observation-based adaptation.

#### Appendix I. Extending TD-MPC2 to Discrete Action Spaces
_p.29_
**总结**
The authors leave discrete action spaces for future work and mention the possibility of different search methods such as MCTS.

**分析**
Two grasp offsets are a small discrete set. Exact comparison is cheaper and easier to interpret than continuous sampling or tree search for this experiment.

#### Appendix J. Test-Time Regularization for Offline RL
_p.30_
**总结**
The appendix tests a planning-time penalty based on value-ensemble disagreement for an offline multi-task model, with mixed effects as penalty strength changes.

**分析**
A learned model may be overconfident outside replay coverage. Calibrate and evaluate any uncertainty-based switching rule on held-out paired data before using it.

#### Appendix K. Additional Multi-task Results
_p.31_
**总结**
Additional results compare model-size trends across 15-, 30-, and 80-task datasets and show stronger normalized performance as capacity increases within each tested suite.

**分析**
Dataset diversity, composition and model capacity change what can be concluded across the curves. A small-grasp dataset calls for measuring data coverage before increasing capacity.

### 关键引文

### 论文图表

![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig01.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig02.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig03.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig04.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig05.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig06.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig07.png]]



![[Attachments/TheOneWAM/TD-MPC2－ Scalable, Robust World Models for Continuous Control/MSWN3XVN_fig08.png]]



### Zotero 高亮

### Zotero 笔记


## 参考意义

### 风险与威胁
1. The visual DMControl study and the original ManiSkill2 control benchmarks establish different observation regimes.
2. Aggregate scores average across task types and can hide tasks where a particular model or ablation underperforms.
3. Short rollouts and bootstrapped values can both extrapolate beyond the replay data. Ensemble disagreement is a proxy that needs calibration for any new use.
4. The original reward definitions and dataset collection process should be audited separately before adapting the architecture to an observation-only experiment.

### 总体局限
The benchmark evidence is from simulation. The separate image-based evaluation uses 10 DMControl tasks. The paper leaves discrete-action planning open and gives no direct evidence for pre-pickup grasp ranking from two cameras and finger readings on unseen divided-tray layouts.

### 成本与复现条件
Start with Sections 3.1–3.2 and Appendix H, especially Table 8. Record the observation representation, action unit, reward definition, replay coverage, planner horizon, and evaluation seeds. The default online base in Appendix H has about 5.39M parameters and a 512-dimensional latent state. The published planner uses a short horizon and returns a new decision at each step. Treat these published settings as reproduction details, then tune any skill-level adaptation separately.

### 与我研究的关联
**Before pickup**, form one latent state from the wrist and workspace observations and the available gripper readings. Give both candidate rollouts the same starting observations and the same requested pocket. Branch only on the two candidate grasp offsets. Pass each candidate through the learned skill-conditioned dynamics and score its predicted consequences through release and withdrawal. Choose the candidate with the better predicted placement outcome. With exactly two candidates, evaluate both exhaustively. A frozen skill library supplies candidate executions in place of a learned continuous proposal prior. Future recordings can train or audit the model, while the pre-pickup decision uses the observation prefix available at decision time.

**Test the value of the world model.** Use the same candidate grasps and fresh layouts for a fixed left/right rule, a direct observation-to-outcome predictor, and a latent rollout model. The direct predictor shows whether multi-step prediction adds value. Score the paired choices and check failure modes such as a part resting on the divider using the release and withdrawal views. Keep simulator state out of both training inputs and outcome labels. Treat MPPI as a separate option if the candidate space expands to continuous offsets or longer skill sequences.

### 待追问
1. Which pre-pickup cues carry enough information to rank the two grasp offsets for each target pocket?
2. Does forecasting the latent state after pickup, carry, and release improve out-of-layout accuracy over a direct final-outcome score?
3. How often do release and withdrawal frames expose a divider contact clearly enough for agreement between independent labelers?
4. Does SimNorm improve held-out paired ranking and optimization stability when model size, data, and candidate sets are matched?

### 我的笔记
Suggested reading order: Figure 3 and Sections 3.1–3.2 first for the five modules and planning loop. Read Figure 9 to see which components were ablated, Appendix H for implementation details, and Appendix I for the authors’ discussion of discrete actions. [ICLR 2024 paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html) · [arXiv v2](https://arxiv.org/abs/2310.16828v2)
