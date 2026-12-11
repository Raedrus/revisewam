# Milestone 1 Step 1 · Zero-shot Fixture B evaluation

## Stage 0 · Archived Fixtures B and C

| Fixture | Method | Point | Rank | Seats by seed | AUROC by seed | Brier by seed |
|---|---|---|---|---|---|---|
| B | rvq-v3 | forecast | weighted | 10 / 10 / 10 of 16 | 0.924 / 0.921 / 0.929 | 0.120 / 0.118 / 0.139 |
| B | rvq-v3 | forecast | seat | 10 / 10 / 10 of 16 | 0.921 / 0.912 / 0.929 | 0.143 / 0.142 / 0.168 |
| B | rvq-v2 | forecast | weighted | 10 / 10 / 10 of 16 | 0.887 / 0.912 / 0.934 | 0.120 / 0.118 / 0.180 |
| B | rvq-v2 | forecast | seat | 10 / 10 / 10 of 16 | 0.887 / 0.912 / 0.934 | 0.141 / 0.141 / 0.219 |
| B | original | forecast | weighted | 6 / 7 / 9 of 16 | 0.811 / 0.843 / 0.909 | 0.161 / 0.151 / 0.125 |
| B | original | forecast | seat | 6 / 7 / 9 of 16 | 0.811 / 0.843 / 0.912 | 0.189 / 0.178 / 0.146 |
| B | rvq-v3 | observed_arrival | weighted | 10 / 11 / 10 of 16 | 0.936 / 0.951 / 0.939 | 0.101 / 0.125 / 0.118 |
| B | rvq-v3 | observed_arrival | seat | 10 / 11 / 10 of 16 | 0.943 / 0.934 / 0.929 | 0.124 / 0.157 / 0.146 |
| B | rvq-v2 | observed_arrival | weighted | 10 / 11 / 10 of 16 | 0.845 / 0.939 / 0.909 | 0.123 / 0.124 / 0.156 |
| B | rvq-v2 | observed_arrival | seat | 10 / 11 / 10 of 16 | 0.845 / 0.929 / 0.912 | 0.146 / 0.155 / 0.194 |
| B | original | observed_arrival | weighted | 7 / 7 / 10 of 16 | 0.808 / 0.865 / 0.882 | 0.174 / 0.154 / 0.150 |
| B | original | observed_arrival | seat | 7 / 7 / 10 of 16 | 0.808 / 0.865 / 0.885 | 0.205 / 0.182 / 0.180 |
| C | rvq-v3 | forecast | weighted | 5 / 5 / 5 of 6 | 0.974 / 0.818 / 0.922 | 0.148 / 0.153 / 0.145 |
| C | rvq-v3 | forecast | seat | 5 / 5 / 5 of 6 | 0.974 / 0.818 / 0.922 | 0.153 / 0.146 / 0.150 |
| C | rvq-v2 | forecast | weighted | 3 / 1 / 5 of 6 | 0.675 / 0.610 / 0.870 | 0.379 / 0.379 / 0.149 |
| C | rvq-v2 | forecast | seat | 3 / 1 / 5 of 6 | 0.675 / 0.610 / 0.870 | 0.377 / 0.377 / 0.149 |
| C | original | forecast | weighted | 0 / 0 / 0 of 6 | 0.403 / 0.403 / 0.390 | 0.428 / 0.423 / 0.519 |
| C | original | forecast | seat | 0 / 2 / 0 of 6 | 0.403 / 0.558 / 0.416 | 0.494 / 0.481 / 0.596 |
| C | rvq-v3 | observed_arrival | weighted | 5 / 5 / 5 of 6 | 0.948 / 0.896 / 0.935 | 0.148 / 0.154 / 0.145 |
| C | rvq-v3 | observed_arrival | seat | 5 / 5 / 5 of 6 | 0.935 / 0.896 / 0.922 | 0.154 / 0.147 / 0.151 |
| C | rvq-v2 | observed_arrival | weighted | 5 / 1 / 5 of 6 | 0.896 / 0.545 / 0.870 | 0.367 / 0.378 / 0.140 |
| C | rvq-v2 | observed_arrival | seat | 5 / 1 / 5 of 6 | 0.896 / 0.545 / 0.870 | 0.364 / 0.377 / 0.141 |
| C | original | observed_arrival | weighted | 2 / 2 / 0 of 6 | 0.442 / 0.442 / 0.390 | 0.378 / 0.424 / 0.511 |
| C | original | observed_arrival | seat | 2 / 2 / 1 of 6 | 0.545 / 0.545 / 0.481 | 0.439 / 0.481 / 0.587 |

The published original counts reproduced exactly and the archived oracles were 11/16 and 6/6. These outcomes use blind visual labels. [Archived diagnosis](../diagnosis/DIAGNOSIS.md)

## Stage 4 · Fresh Fixture B

24/32 scenes had an executed seated branch. There were 96/96 lifts, 96/96 arrivals and 96/96 branches that both lifted and arrived. PhysX classified 0 branches as partial seats.

| Method | Point | Rank | Seats of 32 by seed | Seats of oracle by seed | AUROC | Brier | Selected partial seats |
|---|---|---|---|---|---|---|---|
| no_grip_ablation | forecast | weighted | 14 / 10 / 10 of 32 | 14 / 10 / 10 of 24 | 0.581 / 0.627 / 0.708 | 0.217 / 0.218 / 0.221 | 0 / 0 / 0 |
| no_grip_ablation | forecast | seat | 4 / 2 / 4 of 32 | 4 / 2 / 4 of 24 | 0.544 / 0.362 / 0.539 | 0.238 / 0.241 / 0.244 | 0 / 0 / 0 |
| frozen_base_head | forecast | weighted | 2 / 10 / 8 of 32 | 2 / 10 / 8 of 24 | 0.509 / 0.695 / 0.484 | 0.226 / 0.216 / 0.228 | 0 / 0 / 0 |
| frozen_base_head | forecast | seat | 2 / 10 / 2 of 32 | 2 / 10 / 2 of 24 | 0.508 / 0.694 / 0.304 | 0.250 / 0.238 / 0.254 | 0 / 0 / 0 |
| fixed_latent_replay | forecast | weighted | 10 / 2 / 2 of 32 | 10 / 2 / 2 of 24 | 0.430 / 0.313 / 0.453 | 0.226 / 0.232 / 0.268 | 0 / 0 / 0 |
| fixed_latent_replay | forecast | seat | 10 / 2 / 2 of 32 | 10 / 2 / 2 of 24 | 0.407 / 0.289 / 0.473 | 0.236 / 0.243 / 0.286 | 0 / 0 / 0 |
| joint_finetune | forecast | weighted | 20 / 19 / 20 of 32 | 20 / 19 / 20 of 24 | 0.909 / 0.881 / 0.928 | 0.100 / 0.138 / 0.148 | 0 / 0 / 0 |
| joint_finetune | forecast | seat | 20 / 19 / 20 of 32 | 20 / 19 / 20 of 24 | 0.909 / 0.881 / 0.929 | 0.103 / 0.146 / 0.160 | 0 / 0 / 0 |
| direct_rgb_ranker | forecast | weighted | 10 / 10 / 10 of 32 | 10 / 10 / 10 of 24 | 0.799 / 0.812 / 0.742 | 0.166 / 0.173 / 0.247 | 0 / 0 / 0 |
| direct_rgb_ranker | forecast | seat | 10 / 10 / 10 of 32 | 10 / 10 / 10 of 24 | 0.799 / 0.812 / 0.742 | 0.166 / 0.173 / 0.247 | 0 / 0 / 0 |
| original | forecast | weighted | 12 / 16 / 20 of 32 | 12 / 16 / 20 of 24 | 0.807 / 0.847 / 0.921 | 0.163 / 0.140 / 0.104 | 0 / 0 / 0 |
| original | forecast | seat | 12 / 16 / 20 of 32 | 12 / 16 / 20 of 24 | 0.807 / 0.847 / 0.922 | 0.189 / 0.163 / 0.119 | 0 / 0 / 0 |
| rvq-v3 | forecast | weighted | 24 / 24 / 24 of 32 | 24 / 24 / 24 of 24 | 0.967 / 0.964 / 0.966 | 0.068 / 0.068 / 0.088 | 0 / 0 / 0 |
| rvq-v3 | forecast | seat | 24 / 24 / 24 of 32 | 24 / 24 / 24 of 24 | 0.981 / 0.964 / 0.985 | 0.082 / 0.082 / 0.107 | 0 / 0 / 0 |
| rvq-v2 | forecast | weighted | 24 / 24 / 24 of 32 | 24 / 24 / 24 of 24 | 0.942 / 0.950 / 0.962 | 0.101 / 0.067 / 0.128 | 0 / 0 / 0 |
| rvq-v2 | forecast | seat | 24 / 24 / 24 of 32 | 24 / 24 / 24 of 24 | 0.942 / 0.950 / 0.962 | 0.118 / 0.081 / 0.158 | 0 / 0 / 0 |
| original | observed_arrival | weighted | 16 / 16 / 20 of 32 | 16 / 16 / 20 of 24 | 0.828 / 0.883 / 0.884 | 0.158 / 0.145 / 0.130 | 0 / 0 / 0 |
| original | observed_arrival | seat | 16 / 16 / 24 of 32 | 16 / 16 / 24 of 24 | 0.828 / 0.883 / 0.891 | 0.183 / 0.170 / 0.154 | 0 / 0 / 0 |
| rvq-v3 | observed_arrival | weighted | 22 / 24 / 22 of 32 | 22 / 24 / 22 of 24 | 0.948 / 0.951 / 0.960 | 0.085 / 0.104 / 0.092 | 0 / 0 / 0 |
| rvq-v3 | observed_arrival | seat | 22 / 24 / 22 of 32 | 22 / 24 / 22 of 24 | 0.968 / 0.945 / 0.965 | 0.103 / 0.129 / 0.110 | 0 / 0 / 0 |
| rvq-v2 | observed_arrival | weighted | 22 / 24 / 22 of 32 | 22 / 24 / 22 of 24 | 0.859 / 0.934 / 0.929 | 0.125 / 0.101 / 0.141 | 0 / 0 / 0 |
| rvq-v2 | observed_arrival | seat | 22 / 24 / 22 of 32 | 22 / 24 / 22 of 24 | 0.859 / 0.924 / 0.922 | 0.146 / 0.124 / 0.175 | 0 / 0 / 0 |
| constant_-12 | rigid selection | — | 10/32 | 10/24 | 0.556 | 0.375 | 0 |
| constant_12 | rigid selection | — | 12/32 | 12/24 | 0.611 | 0.333 | 0 |
| constant_32 | rigid selection | — | 2/32 | 2/24 | 0.333 | 0.542 | 0 |
| rigid | rigid selection | — | 18/32 | 18/24 | 0.778 | 0.208 | 0 |
| gap_aware | rigid selection | — | 24/32 | 24/24 | 0.944 | 0.083 | 0 |
| Executed oracle | hindsight | — | 24/32 | 24/24 | — | — | — |

Seed sequences are 0 / 1 / 2. Observed-arrival weighting retains forecast transport probabilities and substitutes the observed R code. Constants and RGB rules use one-hot action selections for branch metrics.

## Eight-cell breakdown

| Fixture B cell | Oracle seats of 4 | Lift and arrive of 12 | Partial branches | v3 seats by seed | v3 median margin by seed | v3 selected partials by seed | Observed rescues by seed |
|---|---|---|---|---|---|---|---|
| right/near/free | 4 | 12 | 0 | 4 / 4 / 4 | 0.885 / 0.875 / 0.881 | 0 / 0 / 0 | 0 / 0 / 0 |
| right/near/close | 4 | 12 | 0 | 4 / 4 / 4 | 0.874 / 0.862 / 0.193 | 0 / 0 / 0 | 0 / 0 / 0 |
| right/near/far | 4 | 12 | 0 | 4 / 4 / 4 | 0.885 / 0.875 / 0.881 | 0 / 0 / 0 | 0 / 0 / 0 |
| right/far/free | 4 | 12 | 0 | 4 / 4 / 4 | 0.854 / 0.791 / 0.870 | 0 / 0 / 0 | 0 / 0 / 0 |
| right/far/close | 2 | 12 | 0 | 2 / 2 / 2 | 0.850 / 0.803 / 0.865 | 0 / 0 / 0 | 0 / 0 / 0 |
| right/far/far | 4 | 12 | 0 | 4 / 4 / 4 | 0.854 / 0.791 / 0.870 | 0 / 0 / 0 | 0 / 0 / 0 |
| left/near/free | 2 | 12 | 0 | 2 / 2 / 2 | 0.883 / 0.871 / 0.879 | 0 / 0 / 0 | 0 / 0 / 0 |
| left/far/free | 0 | 12 | 0 | 0 / 0 / 0 | 0.852 / 0.849 / 0.868 | 0 / 0 / 0 | 0 / 0 / 0 |

## rvq-v3 weighted forecast misses

| Cell | Reset | Seed | Seated mm | Forecast | Observed | Attribution |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | No weighted forecast misses on oracle-solvable scenes |

For persistent misses, the values below follow the listed command. The closest centroid is descriptive. All centroid distances and both weighted score vectors are in fixture_b.json.

| Cell | Reset | Seed | mm | PhysX status | Held mm | Top y | Depth mm | Nearest A centroid | L2 | Forecast Q | Observed Q |
|---|---|---|---|---|---|---|---|---|---|---|---|

A rescue following the grip-code substitution implicates the grip forecast for that decision. Persistent misses can reflect reader distribution shift or the V/Q scoring path. Distances and Q scores support diagnosis of these possibilities.

## Routing

- Seed 0 seated 24/24 (minimum 21) at Brier 0.0683. Passed all routing criteria.
- Seed 1 seated 24/24 (minimum 21) at Brier 0.0678. Passed all routing criteria.
- Seed 2 seated 24/24 (minimum 21) at Brier 0.0878. Passed all routing criteria.

**Milestone 1 (Option A — In-Family Zero-Shot Transfer) PASSED.**
**Proceed to Milestone 2 (Fixture C revision).**
Stage 5 pytest passed. [Test log](pytest.log)

[Full fresh results](fixture_b.json)
