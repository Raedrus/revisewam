---
title: "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning"
authors:
  - "Gaoyue Zhou"
  - "Hengkai Pan"
  - "Yann LeCun"
  - "Lerrel Pinto"
year: "2025"
venue: "Proceedings of the 42nd International Conference on Machine Learning"
zotero_key: "JJXT7I8W"
collections:
  - "TheOneWAM"
doi: "10.48550/arXiv.2411.04983"
highlights: 0
reading_time: "0m"
status: "reading"
research_context: "TheOneWAM"
keywords: []
abstract: |-
  The ability to predict future outcomes given control actions is fundamental for physical reasoning. However, such predictive models, often called world models, remains challenging to learn and are typically developed for task-specific solutions with online policy learning. To unlock world models' true potential, we argue that they should 1) be trainable on offline, pre-collected trajectories, 2) support test-time behavior optimization, and 3) facilitate task-agnostic reasoning. To this end, we present DINO World Model (DINO-WM), a new method to model visual dynamics without reconstructing the visual world. DINO-WM leverages spatial patch features pre-trained with DINOv2, enabling it to learn from offline behavioral trajectories by predicting future patch features. This allows DINO-WM to achieve observational goals through action sequence optimization, facilitating task-agnostic planning by treating goal features as prediction targets. We demonstrate that DINO-WM achieves zero-shot behavioral solutions at test time on six environments without expert demonstrations, reward modeling, or pre-learned inverse models, outperforming prior state-of-the-art work across diverse task families such as arbitrarily configured mazes, push manipulation with varied object shapes, and multi-particle scenarios.
---

[[Dashboard|← Dashboard]]

## 论文速览

### 研究背景
A useful visual dynamics model needs to retain the spatial details that matter when an action is applied. Learning this from raw pixels can spend capacity on appearance, while pooling into a global vector can discard location.

### 研究目标
Can offline action-conditioned prediction of pretrained spatial image features support zero-shot goal-image planning across several environments and novel configurations?

### 研究内容
1. **Encode observations as spatial features.** Use frozen DINOv2 patch embeddings and support robot-state conditioning where available.
2. **Forecast the next representation.** Train a causal transformer on offline action-observation trajectories to predict future patch features. An optional decoder is used for visual interpretation.
3. **Choose actions by imagined consequences.** Optimize action sequences with the cross-entropy method and rank their imagined terminal features against a goal image. Replan with fresh observations.

### 主要结论
1. **Six environments.** The paper reports goal-image planning results on Maze, Wall, Reach, PushT, Rope and Granular. In Table 1 DINO-WM reaches 90% success on PushT, compared with 30% for DreamerV3 under the paper’s configuration.
2. **Held-out configurations.** WallRandom, PushObj and GranularRandom test changes in layouts, object shapes or scene configurations. The paper compares feature choices and reports benefits from spatial patch features on more demanding tasks.

### 主要洞见
DINO-WM establishes that a decoder-free, action-conditioned visual forecast can improve planning under a goal-image objective. The patch representation gives a concrete visual prediction baseline.

## 原文精读

### 分章节总结与分析

#### Abstract
_p.1_
**总结**
The abstract proposes action-conditioned patch forecasting for goal-image planning in six environments.

**分析**
The paper’s target feature distance and observation source are central when transferring the method.

#### 1 Introduction
_p.1_
**总结**
The introduction motivates world models that can be trained offline and queried for test-time behavior optimization.

**分析**
The resulting distinction between learned dynamics and the chosen objective fits the tray comparison.

#### 2 Related work
_p.2_
**总结**
The study contrasts video prediction, latent world modeling, and pretrained representations.

**分析**
Read it as a precedent for spatial action-conditioned prediction rather than for task-specific skill chaining.

#### 3 DINO world models
_p.3_
**总结**
The authors formulate observation-based latent dynamics and emphasize fine-grained spatial encoding.

**分析**
A feature useful for estimating state can still discard small cues that decide a placement outcome.

##### 3.1 DINO-based world models
_p.3_
**总结**
A frozen patch encoder supplies targets for a causal action-conditioned transformer. An optional decoder supports human inspection.

**分析**
The causal conditioning prevents the model from seeing future input frames when rolling forward.

##### 3.2 Visual planning with DINO-WM
_p.5_
**总结**
The test-time planner uses a goal image and CEM-based model predictive control on imagined latent trajectories.

**分析**
Exact enumeration can replace iterative search when the choices have already been reduced to two grasps.

#### 4 Experiments
_p.5_
**总结**
The evaluation asks how planning, representation choice, generalization, rollout fidelity and size affect the method.

**分析**
Good results depend on which consequence is rewarded and how it is measured.

##### 4.1 Environments and tasks
_p.5_
**总结**
The six environments span navigation, reaching, pushing and deformation under specified observation goals.

**分析**
Divided-tray release is a different contact regime with a distinct observation and scoring protocol.

##### 4.2 Baselines
_p.6_
**总结**
Comparisons include offline world models and other observation encoder choices.

**分析**
Interpret each comparison within its optimization setup rather than generalizing to every implementation.

##### 4.3 Optimizing behaviors with DINO-WM
_p.6_
**总结**
Table 1 reports success on four suites and Chamfer distance on two deformation suites.

**分析**
Success rates and distances are different metrics, so report them in their own regimes.

##### 4.4 Do pretrained visual representations matter?
_p.6_
**总结**
The authors compare representations including R3M, ImageNet ResNet, and DINO global and patch features.

**分析**
Fine spatial detail is an architectural choice worth matching against the pixel footprint of the gripper.

##### 4.5 Generalizing to novel environment configurations
_p.7_
**总结**
The tests vary wall geometry, pushed shapes, and granular configurations at evaluation.

**分析**
This provides an evaluation precedent for separating layout generalization from resampling the same scene.

##### 4.6 Qualitative comparisons with generative video
_p.8_
**总结**
A qualitative comparison contrasts generated video with the physical consistency of planned rollouts.

**分析**
A plausible video is insufficient evidence that the candidate ranking is physically correct.

##### 4.7 Decoding and interpreting the latents
_p.8_
**总结**
A decoder lets readers inspect latent predictions and compare open-loop rollout quality.

**分析**
In TheOneWAM, synchronized real rollout views are the primary check of a forecasted failure.

##### 4.8 Scaling laws of DINO-WM
_p.9_
**总结**
PushT experiments vary the number of trajectories and report changes in prediction and planning quality.

**分析**
Paired trajectory coverage is more informative than raw image count for a small grasp experiment.

#### 5 Conclusion
_p.9_
**总结**
The conclusion summarizes latent planning and discusses dependence on coverage, representations and optimization.

**分析**
Report the sensory and data limits that could make the same recipe fail on a narrower but more precise task.

#### Impact statement
_p.10_
**总结**
The authors discuss broader relevance and risks of improving visual world models.

**分析**
A deployed robot still requires evidence that its choice rule works in the intended operating range.

#### Appendix A.1. Environments and dataset generation
_p.14_
**总结**
The appendix describes environment-specific actions and how offline trajectories were recorded.

**分析**
Action coverage should be documented before attributing a weak prediction model to architecture.

#### Appendix A.2. Environment families for testing generalization
_p.14_
**总结**
The authors define held-out scene and object families.

**分析**
Keep layout, object and camera variations distinct when choosing transfer conditions.

#### Appendix A.3. Pretraining features
_p.15_
**总结**
The appendix lists pretrained visual encoders and describes patch and global features.

**分析**
An external vision prior should be reported even when the dynamics learns from observations alone.

#### Appendix A.4. Ablations
_p.15_
**总结**
An attention-mask ablation compares history lengths and separates causal from future-aware training.

**分析**
Training on input context that is unavailable at decision time can inflate forecast quality.

#### Appendix A.5. Planning optimization
_p.15_
**总结**
The appendix compares and details planning optimization choices.

**分析**
With only two candidate offsets, report exactly what is enumerated and how each candidate is scored.

#### Appendix A.6. Inference time
_p.17_
**总结**
The authors report model inference and planning time under a defined GPU and optimizer budget.

**分析**
Timing should distinguish one predictive step from a complete candidate-scoring decision.

#### Appendix A.7. Hyperparameters and implementation
_p.17_
**总结**
The appendix records input scale, patch shape, predictor and temporal settings.

**分析**
These settings help test whether a narrow divider or small opening survives the observation encoding.

#### Appendix A.8. Additional planning visualizations
_p.17_
**总结**
Additional examples show planned trajectories and model comparisons across tasks.

**分析**
Use aligned videos to interpret particular errors while relying on held-out scores for claims about transfer.

### 关键引文

### 论文图表

![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig01.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig02.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig03.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig04.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig05.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig06.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig07.png]]



![[Attachments/TheOneWAM/DINO-WM－ World Models on Pre-trained Visual Features enable Zero-shot Planning/JJXT7I8W_fig08.png]]



### Zotero 高亮

### Zotero 笔记


## 参考意义

### 风险与威胁
1. The planning demonstration uses a goal image and depends on offline coverage and feature resolution. It does not establish that the features resolve finger opening, partial seating or a small tray divider from two fixed views.
2. DINOv2 is an external pretrained vision encoder. Define and report the initialization separately when a TheOneWAM experiment requires training from scratch.

### 总体局限
The planning demonstration uses a goal image and depends on offline coverage and feature resolution. It does not establish that the features resolve finger opening, partial seating or a small tray divider from two fixed views.

### 成本与复现条件
Use Sections 3.1–3.2 and Appendix A.7. Match the image resolution, feature encoder, autoregressive context, action budget, goal observations and CEM settings. Separate the paper’s planning objective from simulator-state metrics used for evaluation. Report both single-step and rollout accuracy alongside ranking accuracy.

### 与我研究的关联
**Closest visual-dynamics precedent.** Use separate wrist and workspace streams plus synchronized finger readings, and reconstruct neither image during the core prediction test. A next-observation feature target can train the dynamics without simulator state. The project’s target is a selected pocket, so test a goal-conditioned seating score alongside any terminal latent-distance score. Check whether the gripper and divider remain resolvable after patching or cropping and compare two grasp forecasts to a direct predictor using the same encoder and data.

### 待追问
1. Does a causal visual dynamics model predict the direction of the grasp preference switch on held-out layouts?
2. How do a frozen patch encoder and a from-scratch encoder compare with equal replay and score targets?

### 我的笔记
Publication venue: ICML 2025. [Primary paper record](https://proceedings.mlr.press/v267/zhou25t.html)
