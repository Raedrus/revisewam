---
title: "Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion"
authors:
  - "Marcus Gualtieri"
  - "Robert Platt"
year: "2021"
venue: null
zotero_key: "A3HUQPUR"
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
Robots planning tight placements from partial depth observations have to reason about surfaces they have not seen. Relying on a single completed shape can turn perceptual error into failed grasps or unstable places.

### 研究目标
Does scoring grasps and placements for execution success under perceptual uncertainty improve regrasp planning for partially observed objects?

### 研究内容
1. **Complete partial geometry with uncertainty.** Segment depth observations, complete each object’s point cloud and estimate accuracy at completed points.
2. **Score grasp and place edges.** Compare cost models including contact uncertainty, Monte Carlo sampling, and learned grasp and place success predictors.
3. **Plan to the target placement.** Use the probabilities as additive negative-log costs in a regrasp planner alongside plan length and task cost.

### 主要结论
1. **Physical bin packing.** Table IV reports a place success rate of 91.7% for learned success prediction versus 83.9% for the step-count baseline across 30 episodes with six objects each.
2. **Simulation.** The reported cost comparisons favor uncertainty-aware alternatives in selected regimes. The learned score avoids repeated shape samples and is competitive with the Monte Carlo alternative.

### 主要洞见
This is a direct precedent for separate learned grasp and placement scores inside a planner under imperfect perception. The execution benefit depends on how well the scores reflect actual feasibility.

## 原文精读

### 分章节总结与分析

#### Abstract
_p.1_
**总结**
The paper compares seven costs and reports improved tight packing with uncertainty-aware regrasp planning.

**分析**
The central evidence concerns execution success under perception error.

#### 1 Introduction
_p.1_
**总结**
The introduction explains why partial observations can invalidate grasps or placements planned on completed geometry.

**分析**
Planning quality depends on the reliability of the perception model as well as the search algorithm.

#### 2 Related work
_p.1_
**总结**
The related work surveys regrasp graphs, partially observed manipulation and perception-aware planning.

**分析**
The paper extends a structured planning tradition with learned execution scores.

#### 3 Problem statement
_p.2_
**总结**
The authors specify a move–open–close system with rigid objects, point-cloud sensing and a goal pose.

**分析**
Its quasi-static assumptions bound which dynamics the scores can represent.

#### 4 System overview
_p.2_
**总结**
The system passes segmented and completed geometry to arrangement, regrasp and motion planners.

**分析**
Separating inputs by module makes the benchmark’s supervision assumptions auditable.

##### 4.1 Perception
_p.2_
**总结**
The perception stage segments and completes partially visible objects while estimating geometric uncertainty.

**分析**
An uncertain shape can change both the grasp prediction and the placement prediction.

###### 4.1.1 Object instance segmentation
_p.3_
**总结**
A point-cloud instance model extracts individual object segments and confidence information.

**分析**
An incorrectly assigned point can bias both the downstream shape and cost.

###### 4.1.2 Shape completion
_p.3_
**总结**
A modified point-completion network predicts completed points and their accuracy probabilities.

**分析**
The uncertainty supervision uses geometric ground truth and differs from task-outcome supervision.

##### 4.2 Planning
_p.3_
**总结**
The planning section organizes arrangement, regrasp and motion planning around completed shapes.

**分析**
The heading introduces three distinct stages with different failure modes.

###### 4.2.1 Arrangement planner
_p.3_
**总结**
Arrangement planning proposes candidate goal placements and associated objective values.

**分析**
Packing objective quality and placement execution success should be reported independently.

###### 4.2.2 Regrasp planner
_p.3_
**总结**
The regrasp planner searches for grasp-place sequences leading to the goal.

**分析**
It is the right locus for comparing alternative probability costs.

###### 4.2.3 Motion planner
_p.3_
**总结**
The motion planner turns selected poses into a continuous executable trajectory.

**分析**
An infeasible robot path can invalidate a high outcome score.

#### 5 Regrasp planning under uncertainty
_p.3_
**总结**
The paper turns perceptual uncertainty into a regrasp planning objective.

**分析**
A structured score provides a useful contrast to advancing an observation-conditioned latent trajectory.

##### 5.1 Maximize probability of regrasp plan execution success
_p.4_
**总结**
The planner factorizes joint execution success into stage probabilities and uses their negative logs.

**分析**
The independence approximation can be strained when an early offset persists through the rest of the plan.

##### 5.2 Probability grasps are antipodal and places are stable
_p.4_
**总结**
This section introduces four estimators for grasp antipodality and placement stability.

**分析**
Their target conditions cover physical plausibility at specific steps, with final task success measured separately.

###### 5.2.1 Grasp quality
_p.4_
**总结**
Geometric grasp quality serves as an uncertainty-unaware comparison.

**分析**
It helps show whether accounting for estimation errors changes plan selection.

###### 5.2.2 Monte Carlo
_p.4_
**总结**
Monte Carlo samples plausible reconstructed shapes and tests the candidate grasps and placements.

**分析**
This provides an uncertainty baseline with a larger planning cost.

###### 5.2.3 Contact uncertainty
_p.5_
**总结**
Contact uncertainty estimates feasibility using uncertainty around contact points.

**分析**
The results show why uncertainty confined to contact points can miss relevant geometric errors.

###### 5.2.4 Success prediction
_p.5_
**总结**
The learned score uses separate point-network predictors for grasp and place and simulated labels.

**分析**
A direct score trained on observed paired outcomes would be a cleaner comparison for TheOneWAM’s observation constraint.

#### 6 Experiments
_p.5_
**总结**
The evaluation covers arrangement, packing, and canonical placement through simulations and hardware trials.

**分析**
Different scenes isolate perception error and regrasp feasibility to different degrees.

##### 6.1 Setup
_p.5_
**总结**
The setup defines tasks and uses an arrangement oracle in canonical placement.

**分析**
That oracle isolates regrasping and needs explicit disclosure in any comparison.

##### 6.2 Simulation experiments
_p.5_
**总结**
Simulation evaluates perception and compares planner costs on distinct object regimes.

**分析**
Effect size depends on geometric complexity and how uncertain the completed shape is.

###### 6.2.1 Perception ablation study
_p.6_
**总结**
Oracle segmentation and completion variants quantify how perception influences results.

**分析**
The ablations are diagnostics, not evidence for an observation-only deployment configuration.

###### 6.2.2 Regrasp cost comparison
_p.6_
**总结**
The simulated cost comparison finds that different uncertainty estimators lead on different measures.

**分析**
A single score should be interpreted with its task coverage and outcome definition.

##### 6.3 Real-world experiments
_p.6_
**总结**
Physical packing shows stronger place success for learned and sampling-based uncertainty costs than step count.

**分析**
The comparison is for cost choice in one common planner, a useful design precedent for model ablations.

#### 7 Conclusion
_p.6_
**总结**
The conclusion presents learned success prediction as an effective way to capture geometric uncertainty efficiently.

**分析**
Its strongest applicable lesson is to measure prediction value through downstream ranking and execution.

### 关键引文

### 论文图表

![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig01.png]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig02.png]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig03.png]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig04.jpeg]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig05.png]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig06.png]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig07.jpeg]]



![[Attachments/TheOneWAM/Robotic Pick-and-Place With Uncertain Object Instance Segmentation and Shape Completion/A3HUQPUR_fig08.jpeg]]



### Zotero 高亮

### Zotero 笔记


## 参考意义

### 风险与威胁
1. The separate networks learn from simulated ground-truth antipodality and stability, and take reconstructed point clouds as input. The system also approximates plan success by treating its stages as independent.
2. A placement can fail at a final target for reasons other than temporary support stability. The paper’s costs, tasks and observation stack should be stated when borrowing its result.

### 总体局限
The separate networks learn from simulated ground-truth antipodality and stability, and take reconstructed point clouds as input. The system also approximates plan success by treating its stages as independent.

### 成本与复现条件
Use the reported arrangement, regrasp and motion-planning interfaces. Report seen versus novel shape categories, actual versus predicted grasp and placement success, and planning time. Read Table IV place success separately from packing height and grasp success.

### 与我研究的关联
**Closest outcome-head precedent.** This paper already uses learned grasp and place success probabilities to rank plans. For TheOneWAM, the testable distinction is whether a shared action-conditioned model trained on observable paired recordings improves the pre-pickup rank of the same two grasps over a direct predictor with identical observations. Supervise retention, release, and seating from synchronized recordings and keep simulator geometry out of training. Early retention and final seating can be evaluated separately because they can disagree for a given candidate.

### 待追问
1. Does predicting both retention and seating improve final candidate ranking?
2. Which failures can be labeled consistently from release and withdrawal without simulator access?

### 我的笔记
Publication venue: IEEE Robotics and Automation Letters 2021. [Primary paper record](https://pmc.ncbi.nlm.nih.gov/articles/PMC8022832/)
