# Cross-Embodiment Action Representation for Bimanual Cube Stacking from Wearable Demonstrations

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

Which parts of a wearable stacking demonstration transfer to a dual-arm robot? I collected 349 episodes in six stacking orders, reconstructed metric wrist poses and tested a calibrated retargeting procedure against held-out robot postures. On 1,229 fixed candidate segments, the usable count rose from 449 to 689 and the median nearest-posture distance fell from 1.494 to 0.272 rad. I then compared a learned action forecast with holding the current joints fixed. Across all 798 held-out arms, the median six-joint error favored persistence (0.51° versus 0.97°). On the 187 moving arms, the median favored the model (6.59° versus 8.68°). Human pretraining improved early optimization on 30 robot demonstrations, with the loss ratio approaching one late in training. Full three-cube stacks were observed with a separate robot-fine-tuned policy. A matched physical comparison remains open.

**Keywords.** Cross-embodiment learning · imitation learning · retargeting · bimanual manipulation

## Introduction

When a demonstrator steadies an existing stack, the hand can remain stationary for much longer than it takes to release the next cube (Fig. 1). A forecaster can exploit that imbalance while learning little about the motion that completes the task. The problem deepens at transfer: a human trajectory made feasible in joint coordinates may place the robot in a posture that never occurs in its own demonstrations. Viewed from the wrist, the same cube can then occupy an unfamiliar part of the frame.

![Head-camera views sampled from wearable demonstrations in the three-order montage](figures/observations.jpg)

**Figure 1.** Head-camera views sampled from wearable demonstrations in the three-order montage. The source includes training and held-out human episodes. The footage records how the labels were acquired. [1]

I adapted the upstream HandUMI hardware and implemented the path from synchronized camera, encoder and IMU samples to robot training examples. I evaluated three different claims about that path: metric accuracy of the reconstructed hand, feasibility of its robot posture, and the advantage of human initialization on robot data. All three require a different control. A held-out marker can test the first, a disjoint set of robot postures the second, and a scratch-initialized policy trained on the same robot examples the third. The physical stack observation belongs to the later Cartesian-action model. [2, 1, 3, 4, 5]

## From HandUMI demonstration to robot actions

I built the transfer around the tool center point (TCP) of each wearable gripper (Fig. 2). For every accepted take I synchronized the head and wrist views with jaw-encoder and inertial measurements. MASt3R-SLAM estimated each wrist camera's motion from images. A per-episode visual-inertial scale estimate converted translation into metric units, and a rigid camera-to-TCP offset placed the trajectory at the jaw. Each hand has its own initial pose. Drawing the two paths from their respective origins does not measure the distance between hands. The jaw encoder supplies the opening that a pose trajectory alone cannot specify. [2, 6, 1, 7]

![Two routes from wearable demonstrations to reBot training targets](figures/handumi_pipeline.png)

**Figure 2.** Two routes from wearable demonstrations to reBot training targets. In the first generation each hand is assigned a robot start configuration and tracked with inverse kinematics. The later Cartesian export expresses the motion of each tool in its current frame and keeps the two future jaw openings. The physical stacking observation followed fine-tuning on robot episodes. [1, 3, 7, 5]

In the first generation I anchored the demonstrated motion to a robot start pose, solved a continuous inverse-kinematics sequence and rejected segments that failed feasibility checks. The training targets were differences between these inferred robot joint angles and the joint vector at the query frame. This lets a robot with a particular kinematic chain imitate a displacement, but the same visible hand path can acquire different labels when the solver starts from a different robot posture. I tested that dependence on a fixed set of 1,229 segments (Table II). [1, 3]

The later Cartesian export instead aligns the wearable tool axes to the robot tool convention once, then calculates a target for each future time from the same measured query pose. Let T(t) be the pose of one aligned tool, A its recorded action, and the hatted quantity a model prediction. The following equations show the training label and the corresponding deployment conversion for that hand. [7, 8]

$$
\begin{aligned}A_k &= T(t)^{-1}\,T(t+k\,\Delta t),\\ T^{\rm robot}_{\rm target,k} &= T^{\rm robot}_{\rm now}\,\widehat A_k.\end{aligned}
$$

Each target contains three translations, a six-dimensional rotation representation and the future jaw opening per hand, giving 20 entries for two hands. A 16-step target sampled every 50.05 ms spans 0.80 s. For example, the archived export reports median translation magnitudes of 0.9 mm at step 1 and 7.4 mm at step 16. Both displacements are measured from the query pose. A robot can therefore apply the sixteenth prediction to its current tool pose directly. I used human trajectories to pretrain, then evaluated adaptation with robot data; the hardware ledger records execution cycles and leaves individual stack outcomes unscored. [7, 9, 5]

## Related work and the sensing contract

UMI records human demonstrations with grippers that approximate a robot's task-facing geometry. HandUMI supplies the wearable parallel-jaw mechanism used here. The two hands are fitted with fisheye cameras, inertial sensors and passive jaw encoders. Another camera observes the whole task. The robot and the human do not share joint angles. Jaw aperture and motion in a calibrated tool frame are the common measurements from which a robot action may be constructed. [10, 2, 1]

MASt3R-SLAM recovers wrist-camera motion from images using a learned reconstruction prior. In this pipeline each episode receives a metric scale estimate from an inertial fit. A rigid camera-to-tool transform then places the reconstructed path at the tool center point (TCP) (Fig. 3). A separate ArUco benchmark covered 14 episodes, with ten tracks held out. Median and 90th-percentile scale errors were 4.6% and 17.0%, and the 90th-percentile relative position error at 16 steps was 11.3 mm. Those values characterize the pose-estimation benchmark, not the error of the downstream policy. [6, 1]

![Reconstructed wearable wrist trajectories for one stacking take](figures/wrist.jpg)

**Figure 3.** Reconstructed wearable wrist trajectories for one stacking take. The camera views and spatial traces refer to the same human recording. Each hand has its own visual path and scale estimation problem. [1]

ALOHA and Action Chunking with Transformers illustrate a complementary approach to bimanual imitation. In that system the demonstrator teleoperates the robot and the resulting joint commands already belong to the intended embodiment. Wearable collection removes the robot from the demonstration site. It consequently introduces two quantities that must be estimated here: metric wrist motion and a feasible robot realization. This distinction motivates evaluating pose reconstruction independently of sequence prediction. [11]

X-VLA supplies a soft-prompted cross-embodiment transformer and a released initialization. The central experimental choice here is the action representation used to adapt that model. A pseudo-joint target tests what a robot's kinematics can realize after retargeting. A Cartesian target keeps human motion separate from the particular joint solution, but moves feasibility decisions into execution. Neither representation, on its own, corrects a camera-domain shift. [12, 13, 5]

## Cohort construction and leakage control

One operator completed stacks of red, blue and purple cubes in six orders. The left wrist set the reference clock. Right-wrist and head frames had to be within 20 ms. Of 349 recorded episodes, 284 passed synchronization. Pose, gripper and quality filters left 259 source episodes and 561 bimanual segments of 65 frames. Splitting segments independently would allow the same movement and background into both training and evaluation. The split therefore assigned whole source episodes to one side. [1, 14]

**Table I. Episode cohort by stacking order.** Recount by instructed order from the public episode manifest. “Excluded” denotes a recorded episode with no assigned training or validation split. Distinct source episodes are counted once. [15, 14]

| Bottom-to-top order | Recorded | Training | Held out | Excluded |
| --- | --- | --- | --- | --- |
| RBP | 64 | 43 | 5 | 16 |
| RPB | 62 | 40 | 6 | 16 |
| BRP | 61 | 44 | 4 | 13 |
| BPR | 56 | 35 | 3 | 18 |
| PRB | 55 | 40 | 3 | 12 |
| PBR | 51 | 31 | 5 | 15 |
| Total | 349 | 233 | 26 | 90 |

All six orders are represented on both sides of the split (Table I). The held-out counts range from three to six per order, too few to support a fine-grained ordering of task difficulty. Layouts were not systematically randomized and no operator or scene was reserved. Consequently an episode-disjoint test guards against one concrete leakage mechanism without establishing generalization to new layouts, orders or people. Counts of segments and arm samples are useful for describing the data supplied to a model, but the independent collection event remains the episode. [1, 15]

Attrition also has a physical interpretation. Sixty-five recordings failed synchronization before the 25 additional losses from pose and quality filtering. The retained trajectories describe demonstrations measurable by the rig. A low held-out error can therefore coexist with systematic exclusion of difficult viewpoints or fast motions. The release gives the manifest so that this conditioning can be inspected directly. [15, 1]

### Which acquisition errors survive the quality gates?

The 349 recordings span fifteen sessions by one operator over 2.20 hours. At collection time the next order was chosen from the least represented ones. That scheduling decision explains why all six instructions have substantial coverage, but it does not balance the final validation set: the split was drawn by episode without stratifying by order. It yielded 504 training segments and 57 validation segments. Reporting the six validation counts therefore reveals a design limitation that an apparently balanced acquisition schedule could obscure. [15, 14, 5]

In a later Cartesian reconstruction I examined large apparent state jumps before excluding them. Of 2,598 flagged transitions, 1,482 crossed a time gap. Conversely, 55 very fast raw SLAM steps in 24 training episodes had no tracking-lost flag. In the first case the timestamp is essential to deciding whether a jump represents motion. In the second case trusting the tracker’s status bit would preserve a spurious target. The diagnostic justified checking temporal continuity alongside the estimator flag. These figures belong to the later corpus, so they cannot be subtracted from the first-release split count. [5]

## Retargeting, feasibility and improved collection

The first-generation pipeline anchored each demonstration to a robot start pose and solved a continuous IK sequence (Table II). A near-zero FK residual on an accepted segment tests solver consistency. It cannot establish that the distribution of joint postures resembles the robot's own behavior. Calibration used 30 robot episodes and compared posture statistics against the other 120. This evaluation split is distinct from the 26 human episodes used for forecasting. [3, 5]

**Table II. Retargeting on matched segments.** Retargeting on the same 1,229 candidate segments. Values are the v1 and TR entries in the archived comparison. The posture statistic uses held-out robot data. [3]

| Measurement | Original | Calibrated TR |
| --- | --- | --- |
| Usable segments | 449 / 1,229 | 689 / 1,229 |
| Usable fraction | 36.5% | 56.1% |
| Median nearest robot posture distance | 1.494 rad | 0.272 rad |
| Occupied start-posture clusters | 1 | 100 |

An informative comparator in the same archive is v2, which admitted 819 segments, more than the 689 admitted by TR. Yet its median distance to the robot-posture distribution was 1.206 rad, above TR’s 0.272 rad. A retargeter chosen for maximal data yield can therefore differ from one chosen for postural similarity. Both quantities are measurable before fitting a policy. [3]

![Matched conversion of 1,229 candidate segments](figures/retarget.png)

**Figure 4.** Matched conversion of 1,229 candidate segments. The first three configurations are the v1, v2 and v2r records in the R30 sweep. TR uses its separately recorded calibrated conversion. Each panel retains its own physical unit. [3]

The two configurations with the largest yields illustrate why feasibility alone could not select the configuration (Fig. 4). The archived v2r option accepted 824 segments and brought the median robot-posture distance down to 0.441 rad. TR accepted fewer segments but was closest to the measured robot-posture distribution among these four options. The within-segment overlap further specifies what changed: 447 segments were accepted by both v1 and TR, 242 only by TR, and two only by v1. The net gain of 240 thus includes losses as well as newly feasible examples. A reader can recover all four counts from the conversion record. [3]

The nominal gain of 240 segments accompanies a broader set of initial configurations and a smaller distance to the reference posture distribution. These are geometric and data-yield results. They do not imply that the added segments contribute equally to a physical policy. A subsequent collection asked the operator to make motions more like those of the robot. Sixty new episodes provided ten examples per order. Although the median proportion of over-threshold wrist rotation decreased from 0.144 to 0.067, usable yield increased only from 56.1% to 58.9%. The pooled association between the live motion metric and downstream yield was weak (Spearman −0.11). [16, 5]

Combining 689 older and 307 added segments produced a later 996-segment dataset with 896 training and 100 validation segments from 316 source episodes. The append check retained the old segments bit-for-bit. Its pretraining run stopped at 211.7k of 300k steps, without a robot fine-tuning result from those final-data checkpoints. This dataset lineage matters: the physically observed stacks cannot be attributed to that new collection merely because both appear in the same project. [17, 5]

## Held-out motion prediction

The first-generation X-VLA model was trained on pseudo-joint action chunks. At the 300k-step checkpoint, 399 held-out anchors yielded 798 arm samples. Predicted joints were mapped to TCP positions by forward kinematics. The primary position statistic is the median Euclidean distance to the demonstrated position at horizon k. The moving subset is fixed by the demonstrated displacement at k = 30 being at least 20 mm. It is not redefined at every horizon or selected from predicted motion. [1, 18]

![Median error versus forecast horizon](figures/evaluation.png)

**Figure 5.** Median error versus forecast horizon. The same 187 moving-arm samples are shown at each horizon beside all 798 samples. Under this conditioning, an apparently small overall error masks a substantially harder motion forecast. [18]

**Table III. Forecast error by horizon.** Tail behavior of the same forecast, in mm. Median and p90 are reported separately to expose the distribution within each population. [18]

| Horizon | All p50 | All p90 | Moving p50 | Moving p90 |
| --- | --- | --- | --- | --- |
| 1 | 1.48 | 14.71 | 11.17 | 31.97 |
| 8 | 2.24 | 24.32 | 19.43 | 56.12 |
| 16 | 3.17 | 35.44 | 29.34 | 72.82 |
| 30 | 5.72 | 48.12 | 39.89 | 89.55 |

The k = 30 p90 of 48.12 mm on the full sample exceeds its median by a factor of approximately eight (Table III). Positions in the tail may matter near a narrow target, yet the summary alone cannot identify which misses would destabilize a real cube. At the same horizon, median motion-subset direction cosine was 0.895 (Fig. 5). A forecast can point in approximately the correct direction while missing the endpoint by several centimeters. This explains why direction and absolute position are reported together. [18]

## Stationarity, language and competing explanations

For an anchor at time t and horizon k, let q denote the demonstrated joints and q̂ the forecast. The persistence comparator uses the observed anchor as its forecast for each subsequent horizon. The two predictions are therefore scored against precisely the same future label.

$$
\widehat q^{\rm hold}_{t+k}=q_t,\qquad E_k=\frac{1}{J}\sum_{j=1}^{J}\left|\widehat q_{t+k,j}-q_{t+k,j}\right|.
$$

### How the evaluator aggregates joint error

For each of 399 held-out anchors, the evaluator forms one error for each arm. At the specified horizon it subtracts the demonstrated joint displacement from the forecast, takes the absolute value for each of six arm joints, averages the six values and converts radians to degrees. The stationary comparator uses a zero displacement for every joint. Jaw opening is excluded. The evaluator then takes the median of the arm-level errors in each population. The moving-arm mask uses the demonstrated TCP displacement at horizon 30 (at least 20 mm), separately for each arm, and applies the same mask to both predictors. [18, 19]

An independent calculation from the archived forecasts and reference motions recovered the saved model and stationary scores for both populations at horizons 1, 4, 8, 16 and 30. The 399 anchors came from 57 segments. Of the 187 moving arms, 103 were left arms and 84 were right arms. The released 798-row table reproduces the step-30 medians with the Python standard library. [18, 20, 19]

These two aggregation steps explain why the overall and moving-arm numbers cannot be averaged together. If 8.675° were an arithmetic mean on the 187 moving arms, their contribution alone would put the 798-arm mean at or above 2.03°. The reported overall median, 0.506°, obeys a different rule. With an even sample size the evaluator averages the two central ordered values. [18, 19]

A baseline that holds the current joints fixed is unusually informative for stacking. It is a valid control action throughout a pause and is exactly wrong when an arm must move. At horizon 30, the median arm-level error was 0.97° for the policy and 0.51° for holding still over 798 arms. On the 187 moving arms the medians were 6.59° and 8.68°. Conditioning on motion reverses the ranking and yields an approximately 24% relative reduction against the stationary baseline. These errors are expressed in joint angles. Table III reports endpoint distances in millimeters. [18]

**Table IV. Tests of alternative explanations.** Alternative interpretations and the tests available in the record. [18, 5]

| Hypothesis | Diagnostic | Finding |
| --- | --- | --- |
| The whole-sample score is driven by dwell | Compare the policy to zero action with and without a displacement gate | Baseline wins overall. Policy wins on moving arms |
| The model uses stacking order reliably | Substitute all six prompts for the same input | True prompt ranks 3.55 of six on average |
| Robot-like poses solve image transfer | Compare action directions on wearable and robot inputs | Ego-only checkpoint predicts little correct direction on robot imagery |

The prompt-swap experiment measured 4.8 mm of spread over six prompts against approximately 62 mm of predicted displacement (Table IV). Variation shows sensitivity to text, but the correct prompt's rank was close to the chance expectation of 3.5. Order, scene appearance and observed hand position remain correlated in this single-operator dataset. A stronger instruction test would hold the physical scene fixed and demand different reachable next actions under changed instructions. [5]

## Cartesian actions and low-data robot adaptation

The later pipeline substituted relative Cartesian targets for pseudo-joints. This made it possible to probe kinematic and visual transfer separately. On the archived kinematics analysis, position-only reachability of human poses exceeded 99% for both arms, while full-pose feasibility fell to 72.3% on the left and 74.6% on the right. A deployed IK configuration with the wrist joint locked also struggled on the robot's own poses. A position-only reachability score therefore obscures orientation and implementation constraints. [21, 5]

![Training-loss ratios to the scratch comparator for two human pretraining checkpoints](figures/learning.png)

**Figure 6.** Training-loss ratios to the scratch comparator for two human pretraining checkpoints. Points are matched step windows from the archived R30 study, with one run per arm. The line at one indicates equal loss. No closed-loop or held-out outcome is plotted. [4]

For 30 robot episodes, initialization from the 300k-step human model reduced the mean loss ratio to 0.493 at 1k–5k steps (Fig. 6). It rose to 0.856 at 50k–100k, 0.914 at 100k–150k and 0.998 at 250k–300k. The 100k-step human initialization reached 1.021 at 100k–150k. The ordering therefore depends on pretraining checkpoint and fine-tuning budget. A comparison at a single early iteration would overstate the persistence of the optimization benefit. [4]

In a separate single-seed study on 312 robot episodes, early training loss at step 200 was 0.244 versus 0.945. By 55–60k steps the loss ratio approached 0.984. Under robot images, an ego-only checkpoint showed near-zero or negative motion-direction agreement in the recorded probe. Changing images while holding state helped locate the visual mismatch. These experiments examine training efficiency and transfer diagnostics. Neither provides a matched physical comparison of final policies. [5]

### A controlled comparison of motion, appearance and initialization

The held-out predictions allow a check of how much the persistence conclusion depends on the motion criterion. The tool-displacement gate at horizon 30 retains 187 arms. A separate joint-motion gate retains 296. In the latter group, the median arm-level error for the model is 4.31°, compared with 5.26° for holding still. These groups overlap. Agreement in the direction of the result supplies a sensitivity check on the original claim while avoiding an unsupported claim of replication. The joint-error comparison includes the full sample as its reference population (Fig. 7). [18]

![Median of arm-level six-joint errors for the learned forecast and the stationary comparator at the same horizon](figures/conditions.png)

**Figure 7.** Median of arm-level six-joint errors for the learned forecast and the stationary comparator at the same horizon. The category labels give the number of arm samples. The two motion subsets need not coincide. [18]

Could the ranking reversal be peculiar to the final checkpoint? I repeated the horizon-30 comparison at every saved 10,000-step interval, including the separate gated exports for the first six checkpoints. At all 30 checkpoints the stored joint-error statistic favored holding still over the full sample and favored the learned predictor on the 187 moving arms. The moving-arm reduction relative to holding still ranged from 11.8% to 25.2%. These are repeated evaluations along one training run on the same evaluation design. They measure sensitivity to checkpoint choice and supply no independent training seeds. [18, 19]

The image/state swap tests address a different failure. In the archived fixed-input diagnostic, forecasts with human images had motion-direction cosine between 0.66 and 0.94, while the range with robot images was −0.25 to 0.49. Separately, the ego-only model on robot frames scored −0.05 and −0.03 for the two arms at horizon eight, where the robot-trained model scored 0.81 and 0.77 on its training frames. These measurements are archived diagnostics, not held-out hardware outcomes. They nevertheless identify the appearance channel as an obstacle even before autonomous grasping is attempted. [5]

The comparison on 150 robot episodes is informative for a different reason. A paired bootstrap of the ten evaluation episodes gave a 10.0% reduction on the geometric score, with a reported interval of 5.6–14.7% in favor of human initialization. The interval for improvement on moving-arm joint error included zero. All ten episodes appeared in the fine-tuning sets. Even a narrow interval for the first comparison quantifies variability of fit on these ten episodes. A transfer claim would additionally require new robot episodes or counted physical attempts with matched starting states. [5]

An additional check traced anomalous Cartesian jumps backward through conversion. There were 811 gaps in time among 829 apparent jumps above 100 mm. In rows contiguous in time, the ratio of the scaled camera-translation jump to the tool-pose jump was near one at the median of the diagnosed raw events. Rotations at these events were usually small (median 2.7°). That combination points to the reconstructed translation as the main source of the observed jumps. Of the 55 very fast raw steps, 50 stayed displaced and five returned immediately. Treating them all as isolated spikes would handle the two cases inappropriately. The distinction matters if adjacent rows are used as a velocity label or to decide which action chunks should train the model. [22]

## Hardware execution and a single-arm approach study

The operator observed complete three-cube stacks after human pretraining and fine-tuning on 312 robot episodes. The hardware record has entries for 71 checkpoints and 49,431 control cycles. The unit is an executed cycle: several cycles belong to a trajectory, several trajectories may belong to one attempt, and the log has no stack-outcome field. Counting these rows as independent successful or failed stacks would fabricate a denominator. No public robot video accompanies the operator's observation. [9, 5]

**Table V. Single-arm approach controls.** Single-arm sub-study. Each measurement checks a different part of the geometry or execution path. [5]

| Test | Result | Scope |
| --- | --- | --- |
| Robot wrist hand-eye | 13 views, 0.16 px RMS | Camera calibration fit |
| Table-aware conversion | 86 of 107 accepted | Candidate human approach segments |
| Fingertip clearance | Median 12.6 mm, minimum 7.6 mm | Geometry of accepted conversion |
| Logged approach sessions | 192 | Stop reasons, without task outcomes |

The single-arm sub-study exposed a second scaling problem. For a later red-cube collection the inertial scale estimate was nonpositive in 95 of 200 episodes. A cube-based PnP alternative could be compared with the inertial estimate on a separate set where both were available. On 37 valid cases out of 57, the median ratio was 1.062, with a 16th–84th percentile range of 0.959–1.274. Agreement among the valid cases is informative, but the missing cases prevent treating it as an unconditional calibration guarantee. [5]

A shared task frame, wrist hand-eye calibration and table-aware endpoint constraints were then used to test approach conversion (Table V). An accepted conversion indicates a reference pose satisfying the selected geometric gates. It does not guarantee a grasp, a stable stack or even a camera view suitable for the policy. The stop-reason log documents an engineering result in its own right, while deliberately leaving physical success unknown. [5]

## Discussion

The data show three separate transfer bottlenecks. Collection geometry can fail before the learner sees the episode. The evaluation distribution can favor a stationary forecast even when motion matters. Finally, a robot policy can optimize quickly from a human initialization without acquiring a measurable advantage on unseen physical attempts. A single overall error merges the second bottleneck with the first, and a single training-loss curve is silent about the third.

The experimental controls work because they intervene on different variables. Holding a demonstration fixed while swapping prompts tests language dependence. Holding the candidate segments fixed while changing retargeting tests geometry. Holding robot training windows fixed while changing initialization tests optimization. A direct claim about physical transfer would require holding the robot task distribution fixed while changing initialization and counting outcomes. That last comparison is absent. The operator's observation of a completed task and the controlled but offline diagnostics can therefore be reported without asking either to answer the other's question. [3, 18, 4, 5]

### Limitations and a physical test design

The source split separates episodes, but one operator, one scene and six known orders limit the target population. Only 187 arm samples meet the displacement gate, and samples from adjacent horizons remain correlated within demonstrations. A physical comparison could reserve layouts before fine-tuning, balance order and initial cube displacement, and run scratch and pretrained policies on matched layouts. Logging acquisition, placement, release and stack stability for every attempt would reveal whether a training-loss advantage survives to the final stack. The proposed experiment has not been conducted.

## Conclusion

Wearable demonstrations supported measurable bimanual trajectory prediction and improved early robot training fit. However, movement-conditioned error, retargeting quality and physical completion answer different questions. The study provides evidence at each interface and identifies a controlled physical comparison as the missing test of transfer reliability.

## Data and code availability

The episode manifest, split, held-out predictions, retargeting measurements, fine-tuning summaries and hardware cycle ledger are public. Raw demonstration datasets and trained checkpoints are unpublished. Research access to implementation may be requested through the repository. [15, 14, 18, 3, 4, 9] The accompanying script reproduces the quantitative comparisons from those files. [19]

## References

1. [J. H. Lee, “Stacking dataset, pose reconstruction and evaluation protocol,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/results.md)

2. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

3. [J. H. Lee, “Held-out robot posture comparison under alternate retargeting,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/retarget_v2/compare_R30_heldout.json)

4. [J. H. Lee, “Matched training windows on 30 robot episodes,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v4/r30_ablation_summary.json)

5. [J. H. Lee, “Cube-stacking transfer experiments and claims audit,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/FINAL_CLAIMS.md)

6. [R. Murai, E. Dexheimer and A. J. Davison, “MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors,” CVPR, 2025.](https://github.com/rmurai0610/MASt3R-SLAM)

7. [J. H. Lee, “Cartesian stacking export: sensor frames, action contract and integrity checks,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/cart20/SPEC_STATUS_2026-10-01.md)

8. [J. H. Lee, “Relative action encoding and robot-side decoding contract,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/training/UMI_XVLA_CONTRACT.md)

9. [J. H. Lee, “Control cycles on hardware by stacking checkpoint,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v3/hardware_cycles_by_ckpt.csv)

10. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

11. [T. Z. Zhao, V. Kumar, S. Levine and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” Robotics: Science and Systems, 2023.](https://arxiv.org/abs/2304.13705)

12. [J. Zheng et al., “X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model,” arXiv:2510.10274, 2025.](https://arxiv.org/abs/2510.10274)

13. [LeRobot, “X-VLA base,” model card and released weights.](https://huggingface.co/lerobot/xvla-base)

14. [J. H. Lee, “Episode-disjoint training and evaluation split,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/split_index.json)

15. [J. H. Lee, “Wearable stacking episode manifest with collection and split labels,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/episode_manifest.csv)

16. [J. H. Lee, “Robot-like posture and feasibility assessment, HRL80,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/hrl80/hrl80_prereg_report.json)

17. [J. H. Lee, “Final manifest of the reconstructed stacking corpus,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/dataset_v2/final/MANIFEST_final.json)

18. [J. H. Lee, “Held-out evaluation of the 300k-step stacking model,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/eval/300000.json)

19. [J. H. Lee, “Python script reproducing numerical comparisons from the public records,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/report/reproduce_tables.py)

20. [J. H. Lee, “Independent checkpoint audit and per-arm joint-error aggregation,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/report/evidence/README.md)

21. [J. H. Lee, “Wearable and robot trajectory kinematics,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v3/ego_vs_robot/kinematic_summary.json)

22. [J. H. Lee, “Timestamp gaps and raw SLAM jumps in the Cartesian corpus,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/v3/state_jump/STATE_JUMP_ROOT_CAUSE.md)
