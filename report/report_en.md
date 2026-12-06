# From wearable grippers to bimanual cube stacking
Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract
What does a human stacking demonstration teach a robot whose arms, joints and cameras differ from the demonstrator's? I recorded six three-cube stacking orders, recovered metric wrist trajectories and evaluated two ways to represent the actions. On 26 held-out human episodes, the first model's median tool-center-point (TCP) error 30 steps ahead was 5.7 mm across all arm samples and 39.9 mm during motion. A later model initialized from human data and fine-tuned on 312 robot episodes completed full stacks according to the operator. Trial counts and robot footage for those stacks are unavailable. These are distinct tests of trajectory prediction and physical transfer. [1, 2]

![Three human demonstration orders](../media/demo_three_orders.gif)
Figure 1. Head-camera frames sampled from three wearable-gripper demonstrations shown at 2× in the source animation. Two of the displayed episodes belong to training and one to the held-out split.

## Collection and representation
I assembled two hand-worn grippers using BrikHMP18's HandUMI hardware design and instrumented the wrists with IMUs. Wrist cameras measure scene motion, an encoder measures jaw opening and a head camera records the combined workspace. I reconstructed wrist motion using MASt3R-SLAM and estimated metric scale per episode from inertial measurements. This decouples collection from robot availability while introducing a coordinate and camera-domain alignment problem at training time. [1, 5, 6]

Of 349 recorded source episodes, 284 passed synchronization and 259 survived pose and quality checks. The first release yielded 561 bimanual segments. The split kept all segments from a source episode together, assigning 233 episodes to training and 26 to evaluation. All six orders occurred in training. The experiment addresses held-out recordings by one operator in one scene. [1, 3]

<!-- page -->

## Motion prediction and a stationary baseline
The first-generation pipeline converted human motion into robot joint labels and trained X-VLA on the resulting sequences. I evaluated the 300k-step checkpoint on 399 anchors, yielding 798 arm samples. Forward kinematics maps the predicted joints to TCP position. The moving subset comprises 187 arm samples whose demonstrated displacement reaches 20 mm at step 30. The same forecast can look accurate when the task is dominated by dwell periods. [1, 2, 7]

| At 30 steps unless indicated | All arms | Moving arms |
|---|---|---|
| Median TCP error, step 1 | 1.5 mm | 11.2 mm |
| Median TCP error, step 30 | 5.7 mm | 39.9 mm |
| Joint MAE, policy | 0.97° | 6.59° |
| Joint MAE, no motion | 0.51° | 8.68° |

On the full sample the stationary baseline has lower mean absolute joint error. The ordering reverses on moving samples. A prompt-swap test also weakens an instruction-following interpretation: the true stacking order ranked 3.55 out of six, close to the chance mean of 3.5. Varying a prompt changes the prediction, but this test gives little evidence that the changes favor the requested order. [2, 4]

## What transferred to the robot
The next pipeline represented actions directly in relative Cartesian coordinates. On a matched single-seed fine-tuning comparison with 312 robot episodes, human initialization reduced training loss from 0.945 to 0.244 at step 200. The ratio of losses approached 0.984 near 55–60k steps. A separate 150-episode study favored human initialization by 10% on its geometric score, but the ten evaluation episodes appeared in both fine-tuning sets. Neither comparison estimates a held-out robot benefit. [4]

Operator-observed full stacks establish that the fine-tuned controller could complete the task in some runs. The experiment did not count attempts, record their video or pair the runs with a scratch controller. A decisive transfer test would compare initializations on the same disjoint layouts and score complete stacks per attempt, including misses and resets. Public artifacts include the split, prediction metrics and hardware execution counts. Raw datasets and checkpoints are unpublished. Research access to the implementation may be requested through the repository. [1–4]

<!-- page -->

## References and experimental records

1. [Lee, J. H. Dataset, wearable capture, splitting and evaluation protocol.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/results.md)

2. [Lee, J. H. Predictions at 300k steps. Held-out metric record.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/eval/300000.json)

3. [Lee, J. H. Source-episode split index.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/split_index.json)

4. [Lee, J. H. Transfer experiments, baselines and evidence audit.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/FINAL_CLAIMS.md)

5. [BrikHMP18. HandUMI wearable parallel-jaw gripper. Hardware design.](https://github.com/murobotics-ai/handumi-hw)

6. [Murai, R., Dexheimer, E. and Davison, A. J. MASt3R-SLAM. CVPR, 2025.](https://github.com/rmurai0610/MASt3R-SLAM)

7. [LeRobot. X-VLA base model and model card.](https://huggingface.co/lerobot/xvla-base)
