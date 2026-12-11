---
title: "Pick2Place: Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance"
authors:
  - "Zhanpeng He"
  - "Nikhil Chavan-Dafle"
  - "Jinwook Huh"
  - "Shuran Song"
  - "Volkan Isler"
year: "2023"
venue: null
zotero_key: "29ZM2ZCJ"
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
A grasp that lifts an object can still constrain the orientation and clearance available at its destination. Pick2Place studies this dependence for insertion and shelf placement in 6-DoF.

### 研究目标
Can a robot choose a feasible grasp for a desired placement by reasoning about the object geometry and the scene from candidate insertion directions?

### 研究内容
1. **Couple pick and place geometrically.** Translate a sampled grasp and insertion direction into a candidate object rotation by assuming the object stays rigidly attached to the gripper.
2. **Score candidate destinations.** Encode a reconstructed object as a TSDF and render scene depth from a candidate virtual viewpoint with NeRF. Cross-correlate the encoded geometry to predict a dense perspective affordance map.
3. **Check execution feasibility.** Sample diverse grasp and direction proposals and rank their placements while considering the robot workspace, inverse kinematics and collision constraints.

### 主要结论
1. **Insertion.** With 100 demonstrations, Table I reports 89% in-distribution and 75% out-of-distribution success, versus 81% and 20% for TransporterNet-SE(3).
2. **Shelf placement.** Table II reports 89% in a fully accessible workspace and 78% in a limited workspace, versus 80% and 53% for TransporterNet-SE(3).
3. **Physical demonstration.** Section IV-D describes a real Kinova setup with wrist RGB acquisition and a reconstructed scene. The table percentages above refer to their corresponding benchmark conditions.

### 主要洞见
Placement compatibility can guide the grasp before pickup. Pick2Place obtains that compatibility with learned spatial affordances and an explicit geometric mapping between picking and placing.

## 原文精读

### 分章节总结与分析

#### Abstract
_p.1_
**总结**
The abstract connects 6-DoF grasp estimation to constrained downstream placement.

**分析**
The relevant contribution is the coupling between picking and placing rather than pickup success in isolation.

#### 1 Introduction
_p.1_
**总结**
The introduction motivates insertion and placement-aware grasping in clutter.

**分析**
This establishes that downstream placement can rationally favor a different pickup.

#### 2 Related work
_p.2_
**总结**
The related-work section introduces grasping, placement, task-aware manipulation and scene rendering as the relevant ingredients.

**分析**
These ingredients motivate comparing geometric ranking with learned trajectory-based ranking.

##### 2.1 Grasp planning
_p.2_
**总结**
Existing grasping methods propose physically plausible pickup poses from sensed observations.

**分析**
The validity of a pickup proposal alone does not resolve compatibility with the destination.

##### 2.2 Object placement
_p.2_
**总结**
The paper positions placement affordances alongside general object-placement methods.

**分析**
Stable support and feasible approach are different checks even when both use scene geometry.

##### 2.3 Task-aware grasping and manipulation
_p.2_
**总结**
The authors discuss methods that jointly consider task constraints, picking and placing.

**分析**
Goal-conditioned grasp choice has precedents outside world models.

##### 2.4 Neural radiance fields
_p.2_
**总结**
NeRF gives a renderable scene representation for novel views.

**分析**
View quality and scene capture cost can materially affect the affordance scorer.

#### 3 Method
_p.2_
**总结**
The method treats candidate picking and placing as a coupled 6-DoF search.

**分析**
The model’s learned component scores candidate placements in a geometrically constructed representation.

##### 3.1 Problem formulation
_p.2_
**总结**
The problem is formulated around object transformation and insertion direction with a deterministic relation to pickup.

**分析**
Rigid transforms make the search tractable, and define a useful reference when contact dynamics complicate placement.

##### 3.2 Learning perspective affordances for placing
_p.3_
**总结**
Object features and rendered scene features are aligned by perspective and matched with learned cross-correlation.

**分析**
This is a rich geometry-based direct outcome comparator for the same underlying problem.

##### 3.3 Conversion between pick and place
_p.4_
**总结**
The candidate grasp and assumed gripper orientation imply the required rotation of the rigidly held object.

**分析**
The mapping assumes the object remains fixed to the gripper throughout transport.

##### 3.4 Implementation details
_p.4_
**总结**
The implementation uses depth-based shell reconstruction, TSDF features, and a binary affordance loss.

**分析**
Its training target and sensing stack differ from paired, camera-and-finger rollout supervision.

#### 4 Experiments
_p.4_
**总结**
The authors evaluate both L-block insertion and shelf placement with robot feasibility constraints.

**分析**
Separate task-varying factors from input and action differences when reading baseline results.

##### 4.1 Baselines
_p.4_
**总结**
The baselines are a ground-truth state MLP and a 6-DoF TransporterNet adaptation.

**分析**
The GT baseline belongs to the paper’s benchmark and should not be confused with Pick2Place’s runtime inputs.

##### 4.2 6DoF block-insertion
_p.4_
**总结**
Table I compares insertion under in-distribution and held-out fixture rotations at three demonstration counts.

**分析**
This measures generalization in geometry, providing a precedent for a held-out-layout split.

##### 4.3 Placing objects to a shelf
_p.5_
**总结**
The shelf task combines sparse supervision and target placement constraints, including collision avoidance and stable support.

**分析**
Workspace accessibility changes the difficulty, so subset-specific results matter.

##### 4.4 Real robot experiment
_p.6_
**总结**
The real setup computes a NeRF from wrist-acquired views and executes a selected grasp and placement.

**分析**
Its multi-view acquisition protocol makes direct comparison with a fixed two-camera setup inappropriate without controls.

#### 5 Conclusion and future directions
_p.6_
**总结**
The conclusion summarizes placement-aware planning and highlights multi-view capture as a practical cost.

**分析**
The learned result supports reasoning about geometry, leaving observation-trained prediction through release as a distinct comparison.

### 关键引文

### 论文图表

![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig01.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig02.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig03.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig04.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig05.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig06.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig07.jpeg]]



![[Attachments/TheOneWAM/Pick2Place－ Task-aware 6DoF Grasp Estimation via Object-Centric Perspective Affordance/29ZM2ZCJ_fig08.jpeg]]



### Zotero 高亮

### Zotero 笔记


## 参考意义

### 风险与威胁
1. The planning representation uses multiple scene views, object shape reconstruction, and a rigid grasp-to-placement assumption. The paper does not evaluate grip drift during carry or release from two synchronized views.
2. The reported generalization uses the paper’s own fixture rotations and shelf scenes. It establishes no quantitative margin for a divided tray.

### 总体局限
The planning representation uses multiple scene views, object shape reconstruction, and a rigid grasp-to-placement assumption. The paper does not evaluate grip drift during carry or release from two synchronized views.

### 成本与复现条件
Reproduce Table I with matched demonstration counts and the stated rotation splits. Preserve the distinction between the fully accessible and limited-workspace conditions in Table II. Publish what the scene reconstruction, object completion, candidate sampler, and feasibility check observe.

### 与我研究的关联
**Closest task-level precedent.** Cite Pick2Place for selecting the pickup from the downstream placement geometry. TheOneWAM’s experiment targets a narrower comparison: the same two candidate grasp offsets and destination are given to each method, and the model ranks them before pickup from the available wrist and workspace RGB and finger readings. Paired executions can show whether prediction improves over both the fixed pocket rule and an observation-only, direct outcome scorer. Do not claim novelty from using the target placement to choose the grasp on its own.

### 待追问
1. Can the model distinguish geometric clearance from failure after release?
2. What happens if the representation sees the target pocket but cannot resolve a small offset at the gripper?

### 我的笔记
Publication venue: ICRA 2023. [Primary paper record](https://experts.umn.edu/en/publications/pick2place-task-aware-6dof-grasp-estimation-via-object-centric-pe/)
