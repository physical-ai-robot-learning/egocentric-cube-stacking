# Cross-Embodiment Action Representation for Bimanual Cube Stacking from Wearable Demonstrations

Jeong Hwan Lee · 6 December 2026

## Abstract

Wearable demonstrations reduce the need for robot-side collection but introduce mismatches in pose, image appearance and joint parameterization. This study follows six instructed stacking orders from human capture to robot fine-tuning. Of 349 recorded episodes, 259 passed synchronization and quality filtering. On an episode-disjoint human evaluation, the median 30-step tool-center-point error was 5.7 mm overall and 39.9 mm on moving arms. A stationary predictor achieved lower joint error overall, while the learned model achieved lower error during motion. Human initialization reduced early training loss in a later Cartesian-action model, and complete stacks were observed on hardware after fine-tuning. These findings distinguish held-out human trajectory prediction, robot training fit and operator-observed execution.

Cross-embodiment learning · imitation learning · retargeting · bimanual manipulation

![Figure 1](figures/observations.jpg)

Figure 1. Head-camera images from wearable-gripper demonstrations. The source montage contains three stacking orders, including one held-out episode. It records human demonstrations. [1]

## 1. Introduction

Bimanual stacking requires one hand to stabilize or release an object while the other hand moves. Long stationary intervals can dominate an evaluation even when coordinated motion determines task completion. A second problem arises at deployment. The human and robot may reach a similar endpoint with visibly different wrists, images and joint configurations. An accurate human-data forecast alone does not establish transfer to the robot.

This work evaluates three questions separately. How accurately does a policy predict held-out human actions during motion? Does human pretraining alter the course of robot fine-tuning? What evidence supports physical completion? The separation determines the split unit, baseline and outcome appropriate to each question. [1, 2]

## 2. Related work

The Universal Manipulation Interface frames portable gripper motion as an action interface for robot learning. This project uses BrikHMP18's HandUMI design and adds synchronized wrist sensing. MASt3R-SLAM supplies visual wrist motion with a reconstruction prior. Per-episode inertial fitting recovers metric scale to express that motion in a robot-relevant frame. [3, 4, 5, 1]

X-VLA uses a soft-prompted transformer for cross-embodiment visuomotor learning. Here a released X-VLA checkpoint provides a common initialization for studying task-specific human pretraining and robot fine-tuning. This evaluation emphasizes the representation, data split and camera-domain effects on this task. [6, 7]

## 3. Data and methods

One operator stacked red, blue and purple cubes in all six orders. Wrist fisheye cameras, inertial sensors and jaw encoders recorded both hands, while a separate camera observed the workspace. The left wrist supplied the reference clock. The other views had to align within 20 ms. After synchronization, 284 of 349 episodes remained. Pose, gripper and quality filtering retained 259 episodes and produced 561 bimanual segments of 65 frames. [1]

The first pipeline anchored metric wrist trajectories at a robot start pose and used continuity-constrained inverse kinematics to form pseudo-joint action labels. The second pipeline expressed relative Cartesian actions directly. The two generations employed different representations and data processing. Their respective measurements are interpreted within generation. [1, 2]

### 3.1 Retargeting and data curation

In a separate retargeting study, calibration against a small robot subset increased the usable-segment fraction from 36.5% to 56.1% of 1,229 candidates. The median nearest-neighbor posture distance to held-out robot data decreased from 1.49 to 0.27 rad. Calibration and evaluation robot episodes were disjoint in this study. These measures test whether a retargeted configuration resembles the reference posture distribution; they do not test whether the arm places a cube successfully. [8, 2]

## 4. Evaluation protocol

Source episodes were partitioned before model evaluation. The first-generation split comprised 233 training and 26 held-out episodes, or 504 and 57 segments. Evaluation of the 300k-step checkpoint used 399 anchors and 798 arm samples. At each horizon, forward kinematics converts predicted joint positions into TCP coordinates. The error is the Euclidean separation between predicted and demonstrated positions. [9, 10]

$$
e_k=\lVert\hat{p}_{t+k}-p_{t+k}\rVert_2
$$

The motion subset requires a demonstrated displacement of at least 20 mm at step 30. It contains 187 of 798 arm samples. Joint mean absolute error (MAE) is additionally compared against a zero-action predictor. A prompt-swap diagnostic substitutes the six order instructions at matched inputs to test whether the true instruction improves the forecast. [10, 2]

## 5. Results

**Table 1.** Prediction errors on episode-disjoint human demonstrations. TCP values are median position errors. Joint errors are means at horizon 30. [10]

| Metric | All arms | Moving arms |
| --- | --- | --- |
| TCP at step 1 (mm) | 1.5 | 11.2 |
| TCP at step 30 (mm) | 5.7 | 39.9 |
| Policy joint MAE (°) | 0.97 | 6.59 |
| Stationary joint MAE (°) | 0.51 | 8.68 |

The full sample favors the stationary baseline on joint MAE. The ordering reverses on moving samples, where the learned policy reduces joint MAE by approximately 24% relative to the stationary predictor. Positional errors increase with the forecast horizon (Fig. 2). The true order's mean rank in the prompt-swap test was 3.55 of six, compared with the chance expectation of 3.5. These results provide little evidence for order-specific prediction even though the model predicts aspects of hand motion. [10, 2]

![Figure 2](figures/evaluation.png)

**Fig. 2.** Median TCP error across forecast horizons in all 798 arm samples and in the 187-arm motion subset. The subset is defined once by demonstrated displacement at step 30. [10]

### 5.1 Robot transfer

In a matched, single-seed fine-tuning comparison on 312 robot episodes, training loss at step 200 was 0.244 after human initialization and 0.945 from the comparison initialization. By 55–60k steps the loss ratio approached 0.984. In a separate 150-episode study the geometric score favored human initialization by 10%, but all ten evaluation episodes appeared in the fine-tuning sets. The comparison measures fit on seen robot episodes. [2]

A Cartesian-action policy initialized from human data and fine-tuned on 312 robot episodes completed three-cube stacks according to the operator. The records identify checkpoints executed on hardware, while outcomes were not logged per attempt. The operator observation has no accompanying video or trial count. [2]

### 5.2 Low-data adaptation and the single-arm sub-study

In a 30-robot-episode ablation, the 300k-step human initialization gave a mean training-loss ratio to scratch of 0.493 at 1k–5k steps and 0.914 at 100k–150k. A distinct single-arm approach study calibrated a shared task frame and the robot wrist camera. A table-aware conversion accepted 86 of 107 candidate segments. The 192 logged approach sessions recorded stop reasons without trial outcomes. These studies investigate optimization and geometric feasibility at distinct stages of the pipeline. [11, 2]

## 6. Discussion and limitations

Episode-level splitting prevents neighboring segments from the same demonstration appearing in training and evaluation. It does not test unseen stacking orders, layouts, operators or scenes. Conditioning the analysis on motion exposes a useful predictive regime, but it also changes the sampled distribution, so the subset error is reported alongside the overall error. The prompt-swap result raises a further question about whether visually plausible movement uses the task instruction.

The robot-training and deployment evidence cannot establish a causal gain in physical stacking from human initialization. That test requires scratch and human-initialized policies evaluated on the same disjoint layouts, matched robot training budgets and a logged full-stack criterion for every attempt.

## 7. Conclusion

Wearable demonstrations supported metric bimanual motion prediction, with materially different errors during motion and dwell. Human initialization improved early robot training fit. A controlled hardware comparison is still required to quantify its contribution to stacking reliability.

## Data and code availability

The public release provides the episode split, held-out evaluation, selected human recordings and claims audit. Raw datasets and checkpoints are unpublished. Research access to the implementation may be requested through the repository. [9, 10, 2]

## References

1. [J. H. Lee, “Stacking dataset, pose reconstruction and evaluation protocol,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/results.md)

2. [J. H. Lee, “Cube-stacking transfer experiments and claims audit,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/FINAL_CLAIMS.md)

3. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

4. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

5. [R. Murai, E. Dexheimer and A. J. Davison, “MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors,” CVPR, 2025.](https://github.com/rmurai0610/MASt3R-SLAM)

6. [J. Zheng et al., “X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model,” arXiv:2510.10274, 2025.](https://arxiv.org/abs/2510.10274)

7. [LeRobot, “X-VLA base,” model card and released weights.](https://huggingface.co/lerobot/xvla-base)

8. [J. H. Lee, “Held-out robot posture comparison under alternate retargeting,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/retarget_v2/compare_R30_heldout.json)

9. [J. H. Lee, “Episode-disjoint training and evaluation split,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/split_index.json)

10. [J. H. Lee, “Held-out evaluation of the 300k-step stacking model,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/eval/300000.json)

11. [J. H. Lee, “Matched training windows on 30 robot episodes,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v4/r30_ablation_summary.json)
