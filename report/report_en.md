# Cross-Embodiment Action Representation for Bimanual Cube Stacking from Wearable Demonstrations

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

Cross-embodiment imitation requires more than matching hand positions. The same trajectory can imply a different robot posture, a different wrist image and a different admissible action. This study follows six instructed stacking orders from wearable sensing through human-data pretraining and robot fine-tuning. Of 349 recorded episodes, 259 passed synchronization and quality checks. On held-out human demonstrations, median 30-step TCP error was 5.7 mm overall and 39.9 mm on moving arms. A stationary predictor reversed its ranking against the learned model across these populations. Calibrated retargeting improved usable-segment yield from 36.5% to 56.1%. Human initialization reduced early robot training loss, while a physical stacking advantage over scratch remains unmeasured. The paper separates evidence for geometric fidelity, optimization and physical completion.

**Keywords.** Cross-embodiment learning · imitation learning · retargeting · bimanual manipulation

## Introduction

When a demonstrator steadies an existing stack, the hand can remain stationary for much longer than it takes to release the next cube. A forecaster can exploit that imbalance while learning little about the motion that completes the task. The problem deepens at transfer: a human trajectory made feasible in joint coordinates may place the robot in a posture that never occurs in its own demonstrations. Viewed from the wrist, the same cube can then occupy an unfamiliar part of the frame.

![Head-camera views sampled from wearable demonstrations in the three-order montage](figures/observations.jpg)

**Figure 1.** Head-camera views sampled from wearable demonstrations in the three-order montage. The source includes training and held-out human episodes. The footage records how the labels were acquired. [1]

The experiments address three questions in sequence. Does the recovered human signal have metric scale and a defensible split? Does a learned prediction outperform persistence where the demonstrator actually moves? Finally, does human initialization improve the optimization or physical performance of a robot policy? Different experiments answer these questions. The final hardware observation belongs to a later Cartesian-action model and is not the physical realization of the first model's millimeter error. [1, 2, 3]

## Related work and the sensing contract

UMI records human demonstrations with grippers that approximate a robot's task-facing geometry. HandUMI supplies the wearable parallel-jaw mechanism used here. The two hands are fitted with fisheye cameras, inertial sensors and passive jaw encoders. Another camera observes the whole task. The robot and the human do not share joint angles. Jaw aperture and motion in a calibrated tool frame are the common measurements from which a robot action may be constructed. [4, 5, 1]

MASt3R-SLAM recovers wrist-camera motion from images using a learned reconstruction prior. In this pipeline each episode receives a metric scale estimate from an inertial fit. A rigid camera-to-tool transform then places the reconstructed path at the tool center point (TCP). A separate ArUco benchmark covered 14 episodes, with ten tracks held out. Median and 90th-percentile scale errors were 4.6% and 17.0%, and the 90th-percentile relative position error at 16 steps was 11.3 mm. Those values characterize the pose-estimation benchmark, not the error of the downstream policy. [6, 1]

![Reconstructed wearable wrist trajectories for one stacking take](figures/wrist.jpg)

**Figure 2.** Reconstructed wearable wrist trajectories for one stacking take. The camera views and spatial traces refer to the same human recording. Each hand has its own visual path and scale estimation problem. [1]

ALOHA and Action Chunking with Transformers illustrate a complementary approach to bimanual imitation. In that system the demonstrator teleoperates the robot and the resulting joint commands already belong to the intended embodiment. Wearable collection removes the robot from the demonstration site. It consequently introduces two quantities that must be estimated here: metric wrist motion and a feasible robot realization. This distinction motivates evaluating pose reconstruction independently of sequence prediction. [7]

X-VLA supplies a soft-prompted cross-embodiment transformer and a released initialization. The central experimental choice here is the action representation used to adapt that model. A pseudo-joint target tests what a robot's kinematics can realize after retargeting. A Cartesian target keeps human motion separate from the particular joint solution, but moves feasibility decisions into execution. Neither representation, on its own, corrects a camera-domain shift. [8, 9, 3]

## Cohort construction and leakage control

One operator completed stacks of red, blue and purple cubes in six orders. The left wrist set the reference clock. Right-wrist and head frames had to be within 20 ms. Of 349 recorded episodes, 284 passed synchronization. Pose, gripper and quality filters left 259 source episodes and 561 bimanual segments of 65 frames. Splitting segments independently would allow the same movement and background into both training and evaluation. The split therefore assigned whole source episodes to one side. [1, 10]

**Table 1.** Recount by instructed order from the public episode manifest. “Excluded” denotes a recorded episode with no assigned training or validation split. Distinct source episodes are counted once. [11, 10]

| Bottom-to-top order | Recorded | Training | Held out | Excluded |
| --- | --- | --- | --- | --- |
| RBP | 64 | 43 | 5 | 16 |
| RPB | 62 | 40 | 6 | 16 |
| BRP | 61 | 44 | 4 | 13 |
| BPR | 56 | 35 | 3 | 18 |
| PRB | 55 | 40 | 3 | 12 |
| PBR | 51 | 31 | 5 | 15 |
| Total | 349 | 233 | 26 | 90 |

All six orders are represented on both sides of the split. The held-out counts range from three to six per order, too few to support a fine-grained ordering of task difficulty. Layouts were not systematically randomized and no operator or scene was reserved. Consequently an episode-disjoint test guards against one concrete leakage mechanism without establishing generalization to new layouts, orders or people. Counts of segments and arm samples are useful for describing the data supplied to a model, but the independent collection event remains the episode. [1, 11]

Attrition also has a physical interpretation. Sixty-five recordings failed synchronization before the 25 additional losses from pose and quality filtering. The retained trajectories describe demonstrations measurable by the rig. A low held-out error can therefore coexist with systematic exclusion of difficult viewpoints or fast motions. The release gives the manifest so that this conditioning can be inspected directly. [11, 1]

## Retargeting, feasibility and improved collection

The first-generation pipeline anchored each demonstration to a robot start pose and solved a continuous IK sequence. A near-zero FK residual on an accepted segment tests solver consistency. It cannot establish that the distribution of joint postures resembles the robot's own behavior. Calibration used 30 robot episodes and compared posture statistics against the other 120. This evaluation split is distinct from the 26 human episodes used for forecasting. [12, 3]

**Table 2.** Retargeting on the same 1,229 candidate segments. Values are the v1 and TR entries in the archived comparison. The posture statistic uses held-out robot data. [12]

| Measurement | Original | Calibrated TR |
| --- | --- | --- |
| Usable segments | 449 / 1,229 | 689 / 1,229 |
| Usable fraction | 36.5% | 56.1% |
| Median nearest robot posture distance | 1.494 rad | 0.272 rad |
| Occupied start-posture clusters | 1 | 100 |

An informative comparator in the same archive is v2, which admitted 819 segments, more than the 689 admitted by TR. Yet its median distance to the robot-posture distribution was 1.206 rad, above TR’s 0.272 rad. A retargeter chosen for maximal data yield can therefore differ from one chosen for postural similarity. Both quantities are measurable before fitting a policy. [12]

The nominal gain of 240 segments accompanies a broader set of initial configurations and a smaller distance to the reference posture distribution. These are geometric and data-yield results. They do not imply that the added segments contribute equally to a physical policy. A subsequent collection asked the operator to make motions more like those of the robot. Sixty new episodes provided ten examples per order. Although the median proportion of over-threshold wrist rotation decreased from 0.144 to 0.067, usable yield increased only from 56.1% to 58.9%. The pooled association between the live motion metric and downstream yield was weak (Spearman −0.11). [13, 3]

Combining 689 older and 307 added segments produced a later 996-segment dataset with 896 training and 100 validation segments from 316 source episodes. The append check retained the old segments bit-for-bit. Its pretraining run stopped at 211.7k of 300k steps, without a robot fine-tuning result from those final-data checkpoints. This dataset lineage matters: the physically observed stacks cannot be attributed to that new collection merely because both appear in the same project. [14, 3]

## Held-out motion prediction

The first-generation X-VLA model was trained on pseudo-joint action chunks. At the 300k-step checkpoint, 399 held-out anchors yielded 798 arm samples. Predicted joints were mapped to TCP positions by forward kinematics. The primary position statistic is the median Euclidean distance to the demonstrated position at horizon k. The moving subset is fixed by the demonstrated displacement at k = 30 being at least 20 mm. It is not redefined at every horizon or selected from predicted motion. [1, 2]

![Median error versus forecast horizon](figures/evaluation.png)

**Figure 3.** Median error versus forecast horizon. The same 187 moving-arm samples are shown at each horizon beside all 798 samples. Under this conditioning, an apparently small overall error masks a substantially harder motion forecast. [2]

**Table 3.** Tail behavior of the same forecast, in mm. Median and p90 are reported separately to expose the distribution within each population. [2]

| Horizon | All p50 | All p90 | Moving p50 | Moving p90 |
| --- | --- | --- | --- | --- |
| 1 | 1.48 | 14.71 | 11.17 | 31.97 |
| 8 | 2.24 | 24.32 | 19.43 | 56.12 |
| 16 | 3.17 | 35.44 | 29.34 | 72.82 |
| 30 | 5.72 | 48.12 | 39.89 | 89.55 |

The k = 30 p90 of 48.12 mm on the full sample exceeds its median by a factor of approximately eight. Positions in the tail may matter near a narrow target, yet the summary alone cannot identify which misses would destabilize a real cube. At the same horizon, median motion-subset direction cosine was 0.895. A forecast can point in approximately the correct direction while missing the endpoint by several centimeters. This explains why direction and absolute position are reported together. [2]

## Stationarity, language and competing explanations

For an anchor at time t and horizon k, let q denote the demonstrated joints and q̂ the forecast. The persistence comparator uses the observed anchor as its forecast for each subsequent horizon. The two predictions are therefore scored against precisely the same future label.

$$
\widehat q^{\rm hold}_{t+k}=q_t,\qquad E_k=\frac{1}{J}\sum_{j=1}^{J}\left|\widehat q_{t+k,j}-q_{t+k,j}\right|.
$$

A baseline that holds the current joints fixed is unusually informative for stacking. It is a valid control action throughout a pause and is exactly wrong when an arm must move. At horizon 30, policy and baseline joint MAE were 0.97° and 0.51° across all samples. In the moving subset they were 6.59° and 8.68°. Conditioning on motion reverses the ranking and yields an approximately 24% relative reduction against the stationary baseline. These numbers refer to joint angles. They should not be compared numerically with the TCP position errors on the previous page. [2]

**Table 4.** Alternative interpretations and the tests available in the record. [2, 3]

| Hypothesis | Diagnostic | Finding |
| --- | --- | --- |
| The whole-sample score is driven by dwell | Compare the policy to zero action with and without a displacement gate | Baseline wins overall. Policy wins on moving arms |
| The model uses stacking order reliably | Substitute all six prompts for the same input | True prompt ranks 3.55 of six on average |
| Robot-like poses solve image transfer | Compare action directions on wearable and robot inputs | Ego-only checkpoint predicts little correct direction on robot imagery |

The prompt-swap experiment measured 4.8 mm of spread over six prompts against approximately 62 mm of predicted displacement. Variation shows sensitivity to text, but the correct prompt's rank was close to the chance expectation of 3.5. Order, scene appearance and observed hand position remain correlated in this single-operator dataset. A stronger instruction test would hold the physical scene fixed and demand different reachable next actions under changed instructions. [3]

The independently tabulated joint-motion gate admits 296 arm samples. At horizon 30, the measured joint MAE is 4.31° for the model and 5.26° for persistence under this definition. The direction of the conditional advantage survives the change of gate, although its magnitude changes and the two subsets overlap. [2]

A separate matched fine-tuning comparison on 150 robot episodes favored human initialization by 10% on a geometric score. The ten evaluation episodes were inside both fine-tuning sets. Resampling the episodes can describe uncertainty about their average fit. It cannot turn those episodes into held-out data. The appropriate conclusion is narrower than the one supported by the episode-disjoint human test, even if the nominal improvement appears larger. [3]

## Cartesian actions and low-data robot adaptation

The later pipeline substituted relative Cartesian targets for pseudo-joints. This made it possible to probe kinematic and visual transfer separately. On the archived kinematics analysis, position-only reachability of human poses exceeded 99% for both arms, while full-pose feasibility fell to 72.3% on the left and 74.6% on the right. A deployed IK configuration with the wrist joint locked also struggled on the robot's own poses. A position-only reachability score therefore obscures orientation and implementation constraints. [15, 3]

![Training-loss ratios to the scratch comparator for two human pretraining checkpoints](figures/learning.png)

**Figure 4.** Training-loss ratios to the scratch comparator for two human pretraining checkpoints. Points are matched step windows from the archived R30 study, with one run per arm. The line at one indicates equal loss. No closed-loop or held-out outcome is plotted. [16]

For 30 robot episodes, initialization from the 300k-step human model reduced the mean loss ratio to 0.493 at 1k–5k steps. It rose to 0.856 at 50k–100k, 0.914 at 100k–150k and 0.998 at 250k–300k. The 100k-step human initialization reached 1.021 at 100k–150k. The ordering therefore depends on pretraining checkpoint and fine-tuning budget. A comparison at a single early iteration would overstate the persistence of the optimization benefit. [16]

In a separate single-seed study on 312 robot episodes, early training loss at step 200 was 0.244 versus 0.945. By 55–60k steps the loss ratio approached 0.984. Under robot images, an ego-only checkpoint showed near-zero or negative motion-direction agreement in the recorded probe. Changing images while holding state helped locate the visual mismatch. These experiments examine training efficiency and transfer diagnostics. Neither provides a matched physical comparison of final policies. [3]

## Hardware execution and a single-arm approach study

The operator observed complete three-cube stacks after human pretraining and fine-tuning on 312 robot episodes. The hardware record has entries for 71 checkpoints and 49,431 control cycles. The unit is an executed cycle: several cycles belong to a trajectory, several trajectories may belong to one attempt, and the log has no stack-outcome field. Counting these rows as independent successful or failed stacks would fabricate a denominator. No public robot video accompanies the operator's observation. [17, 3]

**Table 5.** Single-arm sub-study. Each measurement checks a different part of the geometry or execution path. [3]

| Test | Result | Scope |
| --- | --- | --- |
| Robot wrist hand-eye | 13 views, 0.16 px RMS | Camera calibration fit |
| Table-aware conversion | 86 of 107 accepted | Candidate human approach segments |
| Fingertip clearance | Median 12.6 mm, minimum 7.6 mm | Geometry of accepted conversion |
| Logged approach sessions | 192 | Stop reasons, without task outcomes |

The single-arm sub-study exposed a second scaling problem. For a later red-cube collection the inertial scale estimate was nonpositive in 95 of 200 episodes. A cube-based PnP alternative could be compared with the inertial estimate on a separate set where both were available. On 37 valid cases out of 57, the median ratio was 1.062, with a 16th–84th percentile range of 0.959–1.274. Agreement among the valid cases is informative, but the missing cases prevent treating it as an unconditional calibration guarantee. [3]

A shared task frame, wrist hand-eye calibration and table-aware endpoint constraints were then used to test approach conversion. An accepted conversion indicates a reference pose satisfying the selected geometric gates. It does not guarantee a grasp, a stable stack or even a camera view suitable for the policy. The stop-reason log documents an engineering result in its own right, while deliberately leaving physical success unknown. [3]

## Discussion

The data show three separate transfer bottlenecks. Collection geometry can fail before the learner sees the episode. The evaluation distribution can favor a stationary forecast even when motion matters. Finally, a robot policy can optimize quickly from a human initialization without acquiring a measurable advantage on unseen physical attempts. A single overall error merges the second bottleneck with the first, and a single training-loss curve is silent about the third.

The experimental controls work because they intervene on different variables. Holding a demonstration fixed while swapping prompts tests language dependence. Holding the candidate segments fixed while changing retargeting tests geometry. Holding robot training windows fixed while changing initialization tests optimization. A direct claim about physical transfer would require holding the robot task distribution fixed while changing initialization and counting outcomes. That last comparison is absent. The operator's observation of a completed task and the controlled but offline diagnostics can therefore be reported without asking either to answer the other's question. [12, 2, 16, 3]

### Limitations and a physical test design

The source split separates episodes, but one operator, one scene and six known orders limit the target population. Only 187 arm samples meet the displacement gate, and samples from adjacent horizons remain correlated within demonstrations. A physical comparison could reserve layouts before fine-tuning, balance order and initial cube displacement, and run scratch and pretrained policies on matched layouts. Logging acquisition, placement, release and stack stability for every attempt would reveal whether a training-loss advantage survives to the final stack. The proposed experiment has not been conducted.

## Conclusion

Wearable demonstrations supported measurable bimanual trajectory prediction and improved early robot training fit. However, movement-conditioned error, retargeting quality and physical completion answer different questions. The study provides evidence at each interface and identifies a controlled physical comparison as the missing test of transfer reliability.

### Data and code availability

The episode manifest, split, held-out predictions, retargeting measurements, fine-tuning summaries and hardware cycle ledger are public. Raw demonstration datasets and trained checkpoints are unpublished. Research access to implementation may be requested through the repository. [11, 10, 2, 12, 16, 17]

## References

1. [J. H. Lee, “Stacking dataset, pose reconstruction and evaluation protocol,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/results.md)

2. [J. H. Lee, “Held-out evaluation of the 300k-step stacking model,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/eval/300000.json)

3. [J. H. Lee, “Cube-stacking transfer experiments and claims audit,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/FINAL_CLAIMS.md)

4. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

5. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

6. [R. Murai, E. Dexheimer and A. J. Davison, “MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors,” CVPR, 2025.](https://github.com/rmurai0610/MASt3R-SLAM)

7. [T. Z. Zhao, V. Kumar, S. Levine and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” Robotics: Science and Systems, 2023.](https://arxiv.org/abs/2304.13705)

8. [J. Zheng et al., “X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model,” arXiv:2510.10274, 2025.](https://arxiv.org/abs/2510.10274)

9. [LeRobot, “X-VLA base,” model card and released weights.](https://huggingface.co/lerobot/xvla-base)

10. [J. H. Lee, “Episode-disjoint training and evaluation split,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/split_index.json)

11. [J. H. Lee, “Wearable stacking episode manifest with collection and split labels,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/episode_manifest.csv)

12. [J. H. Lee, “Held-out robot posture comparison under alternate retargeting,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/retarget_v2/compare_R30_heldout.json)

13. [J. H. Lee, “Robot-like posture and feasibility assessment, HRL80,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/hrl80/hrl80_prereg_report.json)

14. [J. H. Lee, “Final manifest of the reconstructed stacking corpus,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/dataset_v2/final/MANIFEST_final.json)

15. [J. H. Lee, “Wearable and robot trajectory kinematics,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v3/ego_vs_robot/kinematic_summary.json)

16. [J. H. Lee, “Matched training windows on 30 robot episodes,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v4/r30_ablation_summary.json)

17. [J. H. Lee, “Control cycles on hardware by stacking checkpoint,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v3/hardware_cycles_by_ckpt.csv)
