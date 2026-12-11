---
title: "Generative Skill Chaining: Long-Horizon Skill Planning with Diffusion Models"
authors:
  - "Utkarsh A. Mishra"
  - "Shangjie Xue"
  - "Yongxin Chen"
  - "Danfei Xu"
year: "2023"
venue: "Proceedings of the 7th Conference on Robot Learning"
zotero_key: "IGAX5E8U"
collections:
  - "TheOneWAM"
doi: "10.48550/arXiv.2401.03360"
highlights: 0
reading_time: "0m"
status: "reading"
research_context: "TheOneWAM"
keywords: []
abstract: |-
  Long-horizon tasks, usually characterized by complex subtask dependencies, present a significant challenge in manipulation planning. Skill chaining is a practical approach to solving unseen tasks by combining learned skill priors. However, such methods are myopic if sequenced greedily and face scalability issues with search-based planning strategy. To address these challenges, we introduce Generative Skill Chaining~(GSC), a probabilistic framework that learns skill-centric diffusion models and composes their learned distributions to generate long-horizon plans during inference. GSC samples from all skill models in parallel to efficiently solve unseen tasks while enforcing geometric constraints. We evaluate the method on various long-horizon tasks and demonstrate its capability in reasoning about action dependencies, constraint handling, and generalization, along with its ability to replan in the face of perturbations. We show results in simulation and on real robot to validate the efficiency and scalability of GSC, highlighting its potential for advancing long-horizon task planning. More details are available at: https://generative-skill-chaining.github.io/
---

[[Dashboard|← Dashboard]]

## 论文速览

### 研究背景
An early manipulation skill can leave objects and tools in configurations that make later skills easy or impossible. A greedy sequence may satisfy each local objective and still fail to satisfy the overall task.

### 研究目标
Can separately trained probabilistic skill models be composed to select continuous skill parameters jointly for an unseen, given skill sequence?

### 研究内容
1. **Model skill transitions.** Fit a diffusion model over each primitive’s start state, continuous parameters, and end state from successful rollouts.
2. **Connect adjacent skills.** During denoising, consecutive models share intermediate states so downstream requirements can influence earlier choices.
3. **Guide with constraints.** Use differentiable guidance to bias the denoising process toward task constraints, then evaluate sampled plans and replan after perturbations when needed.

### 主要结论
1. **Unseen skill chains.** The authors evaluate hook reach, constrained packing and rearrangement push in simulation. Table 1 reports competitive or better results than the compared search-based alternatives across the tested skeletons.
2. **Conditioning and replanning.** Toy and manipulation trials show that constraints and bidirectional dependencies change sampled plans. The paper also illustrates real-robot execution and replanning.

### 主要洞见
Generative Skill Chaining makes predictions around skill boundaries and lets later compatibility influence an earlier skill parameter. It is a close precedent for predicting consequences across a skill library.

## 原文精读

### 分章节总结与分析

#### Abstract
_p.1_
**总结**
The paper proposes composing skill-centric diffusion models for long-horizon manipulation planning.

**分析**
The connection to TheOneWAM lies in downstream skill compatibility shaping the pickup.

#### 1 Introduction
_p.1_
**总结**
The introduction motivates long-horizon planning when future subtasks depend on earlier actions.

**分析**
Choosing the best local pickup and choosing the best full manipulation sequence are distinct decision objectives.

#### 2 Related work
_p.2_
**总结**
The paper situates its method among task and motion planning, skill chaining, and generative planning.

**分析**
The read should distinguish search over symbolic skills from continuous parameter planning within a given chain.

#### 3 Preliminaries
_p.3_
**总结**
The formal input is a feasible skeleton, an initial state, skill models, and a goal.

**分析**
This scope makes direct comparisons to unrestricted task planning misleading.

#### 4 Methodology
_p.4_
**总结**
Per-skill transition distributions are composed by their shared intermediate states. Additional guidance can enforce constraints during joint denoising.

**分析**
The matching variable lies at skill boundaries, suggesting where to inspect TheOneWAM’s predicted latent state.

#### 5 Results
_p.6_
**总结**
Toy experiments and predefined manipulation benchmarks probe constraint enforcement, longer dependencies and perturbation response.

**分析**
The tested domains show the value of coordinating multiple stages, while the tested supervision enables a richer planner than the tray setup currently requires.

#### 6 Limitations
_p.8_
**总结**
The authors identify the fixed skeleton, full observability and predefined skills as limitations.

**分析**
The observation-trained tray setting directly changes the full-state assumption.

#### 7 Conclusion
_p.8_
**总结**
The paper concludes that composed skill distributions can generalize to new given sequences and support replanning.

**分析**
Transfer to the tray could preserve skill-boundary reasoning while changing the observations and the search space.

#### Appendix A. Summary of the algorithm
_p.13_
**总结**
Algorithm 1 lists how per-skill scores and constraint gradients populate a joint reverse-diffusion update.

**分析**
This appendix is the main reproduction reference for the interfaces between skill models.

#### Appendix B. Additional discussion
_p.14_
**总结**
The authors discuss dependence on dataset coverage, sequence difficulty and transition model quality. They also describe sampling multiple proposals.

**分析**
A reliable ranker and a diverse sample generator answer different parts of the overall planning problem.

#### Appendix C. Toy domain
_p.15_
**总结**
The toy domain shows an early action with two plausible effects, only one of which suits the next skill.

**分析**
This is a close conceptual analogy to two grasps that both lift but differ in downstream compatibility.

#### Appendix D. Skill descriptions and parametrization
_p.16_
**总结**
The paper defines the controls for picking, placing, pushing and pulling relative to relevant objects.

**分析**
Its continuous action parameters provide a useful contrast to TheOneWAM’s fixed discrete offsets.

#### Appendix E. Task descriptions
_p.17_
**总结**
Detailed skeletons exercise hook reach, constrained packing, and rearrangement push.

**分析**
Individual tasks vary which early decision causes a later failure.

#### Appendix F. Additional results
_p.20_
**总结**
The appendix visualizes a denoising sequence converging toward a possible rearrangement plan.

**分析**
The visualization illustrates the mechanism and does not quantify success on its own.

#### Appendix G. Hardware experiment setup
_p.21_
**总结**
The hardware uses a Franka Panda, an overhead RealSense camera and AprilTags for object pose detection.

**分析**
The state estimator’s structured inputs should be named when comparing sensor requirements.

#### Appendix H. Data collection and real-world experiment details
_p.21_
**总结**
The appendix describes simulated data collection, positive transitions for diffusion and additional failures for success scoring.

**分析**
This separation is useful for designing matched-success/failure rollouts with clear training labels.

### 关键引文

### 论文图表

![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig01.png]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig02.png]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig03.png]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig04.png]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig05.png]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig06.jpeg]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig07.jpeg]]



![[Attachments/TheOneWAM/Generative Skill Chaining－ Long-Horizon Skill Planning with Diffusion Models/IGAX5E8U_fig08.jpeg]]



### Zotero 高亮

### Zotero 笔记


## 参考意义

### 风险与威胁
1. The chain skeleton is given, the modeled state is fully observable and low-dimensional, and skills are predefined. The hardware experiment obtains 6-DoF object poses with AprilTags and uses real-to-simulation reconstruction.
2. The diffusion transition models use successful simulator transitions. The separate success-probability module also sees failures. These supervision sources differ from TheOneWAM’s camera-and-finger data.

### 总体局限
The chain skeleton is given, the modeled state is fully observable and low-dimensional, and skills are predefined. The hardware experiment obtains 6-DoF object poses with AprilTags and uses real-to-simulation reconstruction.

### 成本与复现条件
Read Section 4 with Algorithm 1 and Appendices D and H. Fix the skill library, the input skeleton, the representation of the skill state, the sampling budget, and the constraint guidance at evaluation. Track the frequency of recovery after a perturbation and exact episode success separately.

### 与我研究的关联
**Closest skill-planning precedent.** Treat PICK, CARRY and PLACE as a fixed chain, branch only on the pickup offset, and ask whether the forecast after carry and release changes the pre-pickup decision. GSC provides the rationale for exposing downstream constraints early. TheOneWAM’s first comparison can enumerate its two alternatives and use a shared visual dynamics model. Whether skill-level lookahead outperforms an observation-only direct predictor remains the empirical question.

### 待追问
1. Does a pickup-to-release prediction outperform a pickup-only prediction under the same terminal score?
2. Which useful information should cross from one skill into the next representation?

### 我的笔记
Publication venue: CoRL 2023. [Primary paper record](https://proceedings.mlr.press/v229/mishra23a.html)
