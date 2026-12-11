---
research_id: "theonewam"
status: "active"
---

[[Dashboard|← Dashboard]]

## 研究问题

Can an observation-trained world model choose between candidate grasps before pickup to improve goal-pocket placement on unseen divided-tray layouts?

## 背景与动机

Both grasp offsets can lift the cube. Their placement suitability can depend on the target pocket and visible layout.

## 方法或设计

Compare learned grasp selection with a fixed left/right rule. Score candidate grasps for the requested pocket before pickup, then use paired rollouts to inspect predictions after pickup and through release.

## 数据或材料

Synchronized wrist and workspace RGB, finger readings, and paired executions of two candidate grasps across left and right pockets.

## 当前难点

Establish transfer to fresh layouts and evaluate when sensory cues justify switching away from the left/right rule. Learn from robot observations without simulator ground truth.

## 关键词

world models, TD-MPC2, skill-conditioned planning, grasp selection, divided tray
