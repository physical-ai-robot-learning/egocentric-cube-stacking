# Teaching a two-arm robot to stack cubes from wearable demonstrations

I recorded a person stacking three cubes in six orders, reconstructed the motion of both wrists and converted it into actions for a dual-arm reBot. The project asks which parts of a human demonstration transfer when the camera viewpoint and arm kinematics change. [Paper on cross-embodiment cube stacking (PDF)](report/report_en.pdf) · [Dataset and evaluation](docs/results.md)

![Three human cube-stacking demonstrations captured with wearable grippers](media/demo_three_orders.gif)

Human demonstrations, 2× playback. Two clips come from training episodes and one from a held-out episode. The public footage documents the source of the training labels. [Sample episodes](docs/results.md#sample-data)

## Reading guide

[Result and status](#result-and-status) · [What stage 1 produces: arm trajectories from wrist-camera SLAM](#what-stage-1-produces-arm-trajectories-from-wrist-camera-slam) · [Results, limitations and history](#results-limitations-and-history) · [Hardware and attribution](#hardware-and-attribution) · [What is in this repository](#what-is-in-this-repository)

[Code availability](#code-availability) · [License, acknowledgements and citation](#license-acknowledgements-and-citation)

## Research progression

| Study | What changed and what was learned |
|---|---|
| Metric pose and retargeting | Wrist-camera SLAM and inertial scale estimation produce metric TCP trajectories. Calibrating the retargeting against a small robot set raised the usable segment fraction from 36.5% to 56.1% of 1,229 candidates. The held-out robot posture comparison was disjoint from calibration. [Retargeting record](results/retarget_v2/compare_R30_heldout.json) |
| Relative Cartesian actions | Moving from pseudo-joints to relative Cartesian actions made it possible to probe camera-domain mismatch separately from IK. The ego-only model failed to preserve motion direction on robot images. Image/state swaps identified a strong dependence on camera appearance. [Diagnostics](docs/FINAL_CLAIMS.md) |
| Low-data transfer | In the 30-robot-episode experiment, initialization from the 300k-step wearable checkpoint gave a training-loss ratio of 0.493 to scratch at 1k–5k steps and 0.914 at 100k–150k. These are matched training windows. The experiment has no held-out or closed-loop comparison. [Ablation](results/v4/r30_ablation_summary.json) |
| Single-arm approach sub-study | Calibration defined a shared task frame and aligned the robot wrist camera to the TCP. Table-aware conversion accepted 86 of 107 candidate segments. The 192 logged approach sessions recorded stop reasons, leaving task outcomes unknown. [Calibration, conversion and hardware evidence](docs/FINAL_CLAIMS.md) |

## Result and status

| step | what happens |
|---|---|
| 1 · human demonstrations | 349 bimanual three-cube stacking episodes in 6 instructed stacking orders, recorded with two hand-worn grippers (wrist fisheye camera, IMU and a Feetech jaw-servo encoder for the gripper opening) and a fixed head camera |
| 2 · metric wrist poses | wrist-camera SLAM with a per-episode IMU visual–inertial scale; gripper, sync and quality gates |
| 3 · robot action representation | first pseudo-joint trajectories (Gen-1); from version 3 directly the robot's relative-Cartesian action contract (Gen-2) |
| 4 · learning | X-VLA pretrained on the human data, then fine-tuned on robot episodes; scratch baselines and a 30-episode low-data ablation |
| 5 · robot | checkpoints executed on the robot in closed loop (observed, not counted) |

**Key findings**

- **Offline result (Gen-1).** On 26 held-out episodes the 300k ego-pretrained model has a median TCP error of 1.5 / 5.7 mm
  (k=1 / k=30); the stacking instruction changes predictions but does not make them more accurate.
- **Ego pretrain → robot fine-tuning.** After 250k steps of R150 fine-tuning, the ego-initialised model beats scratch on most
  offline metrics (geo −10.0 %), but all 10 evaluation episodes are inside both fine-tuning sets, so this measures fit, not generalisation.
- **Transfer diagnostics (Gen-2).** Ego initialisation lowers early robot fine-tuning loss, and the advantage disappears
  with more steps; the ego-only policy does not transfer to robot camera images, and the gap is visual.
- **No closed-loop success rate** is reported anywhere in this repository (see [What this repository does not show](#what-this-repository-does-not-show)).

**Status: offline evaluation and training diagnostics.** Version-3 checkpoints were executed on the robot, and an
ego-initialized model fine-tuned on 312 robot episodes completed full three-cube stacks in closed loop (operator
observation; trials not counted, no video). This repository reports **no closed-loop success rate**.

Headline offline numbers (26 held-out episodes, final 300k checkpoint; dataset, split and model details in
[`docs/results.md`](docs/results.md)):

| | all arm-samples (798) | moving, TCP ≥ 20 mm by k=30 (187) |
|---|---|---|
| median TCP error, k=1 / k=30 | 1.5 / 5.7 mm | 11.2 / 39.9 mm |
| joint MAE k=30 (zero-motion predictor) | 0.97° (0.51°) | 6.59° (8.68°) |
| TCP direction cosine, k=30 | 0.81 | 0.90 |

### What this repository does not show

- No closed-loop success rate (three-cube stacking was observed with B300, but trials were not counted or recorded).
- No held-out or closed-loop comparison of ego-initialized vs scratch v3 models; the matched comparisons are training loss
  (312 episodes to 60k; 30 episodes to 300k).
- No success rate for the single-arm approach (Part II): robot sessions logged stop reasons, not outcomes.
- No transfer of the ego-only policy, or of the robotized wrist images, to robot cameras.
- No generalization to unseen cube layouts (layouts were not recorded) or to unseen stacking orders (all six are in training).
- No benefit on disjoint robot test data: the 10 % R150 gain is measured on episodes inside both fine-tuning sets.
- No transfer to other operators or scenes (one operator, one scene).

## What stage 1 produces: arm trajectories from wrist-camera SLAM

![MASt3R-SLAM wrist trajectories of one stacking take](media/mast3r_trajectories/preview/hrl80_000035_wrist.gif)

*One HRL80 stacking take (order PRB). Left: head camera and both wrist fisheye cameras. Right: MASt3R-SLAM wrist
trajectories of both arms, gravity-aligned (z up), each arm's origin at its start pose, metric scale from the IMU; below,
both grippers (1 = open). Full-resolution videos of three takes (PRB, RBP, PBR):
[`media/mast3r_trajectories/`](media/mast3r_trajectories/) (report Fig. 7). There is no robot-replay video for this
project; the closed-loop stacking runs were observed but not recorded.*

## Results, limitations and history

- Dataset, processing funnel, split, model, sample data, demonstration videos and the report list: [`docs/results.md`](docs/results.md).
- Results of every release (multi-seed retargeting and robot-like collection in v2; Cartesian ego pretraining and transfer
  diagnostics in v3; the R30 ablation and single-arm approach in v4) and the repository maps by release: [`docs/history.md`](docs/history.md).
- Limitations: [What this repository does not show](#what-this-repository-does-not-show) above and the report's Limitations section.

## Hardware and attribution

### Hardware source: HandUMI is not our design

The capture device is **HandUMI**, an open-source hand-worn UMI variant designed and published by **BrikHMP18**
(Apache-2.0). It is **not** our own UMI design.

| what | where | role |
|---|---|---|
| Original hardware design | [murobotics-ai/handumi-hw](https://github.com/murobotics-ai/handumi-hw) (first published as `robonet-ai/handumi-hw`, which now redirects) | the source of the design; we printed it from commit `e58de33` |
| Original software | [murobotics-ai/handumi-sw](https://github.com/murobotics-ai/handumi-sw) (formerly `robonet-ai/handumi-sw`) | we forked it at `33cc437` for an early path; the reported data were not recorded with it |
| Our build copy | [physical-ai-robot-learning/umihand](https://github.com/physical-ai-robot-learning/umihand) | the upstream print files and STEP/BOM as we used them, plus our own changes: 3 modified parts (`mods/`) and the wrist-IMU firmware |
| In this repository | [`hardware/`](hardware/), [`LICENSES/`](LICENSES/) (licence, NOTICE) | same build copy; the [archived hardware study](report/archive/part1_stacking_en_full.pdf) describes the upstream design and our modifications |

Our own contributions on the hardware side are limited to the three modified parts (connector, camera mount, servo
cover), the added Teensy 4.1 + ICM-42688-P wrist IMU that replaces upstream VR tracking, and the fixed head camera.

**Gripper signal.** The cube-stacking gripper labels come from the HandUMI **Feetech jaw servo read as an encoder**
(aperture 0.0675 m). The servos were off from 10-13 to 10-28 (laundry project) and were reinstalled
on 10-29 as torque-off jaw encoders ([egocentric-garment-manipulation](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation)).

## What is in this repository

- `README.md`: this page.
- [`report/`](report/): the [current English research manuscript](report/report_en.pdf), plus the earlier split documents in [`report/archive/`](report/archive/).
- [`media/`](media/): the demonstration GIF, the MASt3R-SLAM wrist-trajectory videos and the head-camera videos of
  three sample episodes.
- [`docs/`](docs/): results and dataset ([`docs/results.md`](docs/results.md)), release history
  ([`docs/history.md`](docs/history.md)), claims and number tables, operations notes, and the design notes, protocols and
  recipes of each stage (collector, CART20 conversion, training, deployment, single-arm sub-study).
- [`results/`](results/): the records behind the reported numbers (CSV / JSON / text summaries).
- [`hardware/`](hardware/): HandUMI build copy (upstream design by BrikHMP18) and our three modified parts.
- [`LICENSE`](LICENSE), [`LICENSES/`](LICENSES/) (HandUMI hardware licence and NOTICE), [`CITATION.cff`](CITATION.cff).

## Code availability

This public version contains documentation, the technical report and media only. The source code (HandUMI collector,
wrist-pose pipeline with MASt3R-SLAM and IMU metric scale, human-to-robot data builders, X-VLA training, robot
deployment) is not publicly released. Research access may be considered upon reasonable request (please open an
issue in this repository). Every number in the previous technical report was checked against its source file by a script
(`736 claims checked, 0 failed.`); that script is part of the non-public code.

The raw dataset, robot datasets and checkpoints are not published. Recording needs the HandUMI rig; MASt3R-SLAM and
training need a GPU node; deployment needs the robot.

## License, acknowledgements and citation

**License.** The documentation, records and media in this repository are licensed under the **PolyForm
Noncommercial License 1.0.0** ([LICENSE](LICENSE)): free for research, teaching, personal and other noncommercial use;
**commercial use is not permitted** without a separate written agreement with the author. Third-party parts keep their licences: the HandUMI
hardware files are Apache-2.0 ([`LICENSES/LICENSE-handumi-hw-apache-2.0.txt`](LICENSES/LICENSE-handumi-hw-apache-2.0.txt),
[`LICENSES/NOTICE-handumi.md`](LICENSES/NOTICE-handumi.md)).

**Acknowledgements.** HandUMI by BrikHMP18 ([murobotics-ai/handumi-hw](https://github.com/murobotics-ai/handumi-hw),
[murobotics-ai/handumi-sw](https://github.com/murobotics-ai/handumi-sw)); [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM);
[LeRobot](https://github.com/huggingface/lerobot) and X-VLA (`lerobot/xvla-base`);
[Universal Manipulation Interface](https://github.com/real-stanford/universal_manipulation_interface).

**Citation.** See [`CITATION.cff`](CITATION.cff):

```bibtex
@software{lee_egocentric_human_demonstrations_2026,
  author = {Lee, Jeong Hwan},
  title  = {Egocentric Human Demonstrations for Robot Manipulation},
  year   = {2026},
  url    = {https://github.com/physical-ai-robot-learning/egocentric-cube-stacking}
}
```
