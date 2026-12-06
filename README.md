# Teaching a two-arm robot to stack cubes from wearable demonstrations

I recorded a person stacking three cubes in six orders, reconstructed the motion of both wrists and converted it into actions for a dual-arm reBot. The project asks which parts of a human demonstration transfer when the camera viewpoint and arm kinematics change. [Technical report (PDF)](report/report_en.pdf) · [한국어 보고서](report/report_ko.pdf) · [Dataset and evaluation](docs/results.md)

![Three human cube-stacking demonstrations captured with wearable grippers](media/demo_three_orders.gif)

Human demonstrations, 2× playback. Two clips come from training episodes and one from a held-out episode. The public footage documents the source of the training labels. [Sample episodes](docs/results.md#sample-data)

## Building the dataset

Of **349** recordings, 284 passed synchronization and 259 passed all quality checks. I recovered metric motion using wrist-camera SLAM and per-episode inertial scale estimates. Keeping each source episode together gave 233 training and 26 held-out episodes. [Split index](results/split_index.json) · [Pose reconstruction](docs/results.md#dataset)

## What the predictions tell us

The first-generation model had a median tool-center-point error of **5.7 mm** at 30 steps over all 798 arm samples. On the 187 moving samples the error was **39.9 mm**. A stationary predictor beat the model on joint error over the full sample, while the model did better during motion. [Held-out metrics](results/eval/300000.json)

A later model used Cartesian actions and human-data initialization before fine-tuning on 312 robot episodes. The operator observed full three-cube stacks in closed loop. These runs have no trial count or video. Matched training curves show that the early loss advantage from human pretraining largely disappeared with continued fine-tuning. [Transfer studies and hardware evidence](docs/FINAL_CLAIMS.md)

<a name="hardware-source-handumi-is-not-our-design"></a>
## Hardware and code availability

The wearable grippers are based on BrikHMP18's HandUMI design. I adapted the rig, timing and pose reconstruction for this study. [Hardware credit and modifications](EXPERIMENTS.md#hardware-source-handumi-is-not-our-design)

<a name="code-availability"></a>
Research access to the source code, datasets and checkpoints can be requested through a repository issue. [Detailed experiments](EXPERIMENTS.md) · [License](LICENSE) · [Citation](CITATION.cff)

<a name="hardware-and-attribution"></a>
<a name="license-acknowledgements-and-citation"></a>
<a name="result-and-status"></a>
<a name="results-limitations-and-history"></a>
<a name="what-is-in-this-repository"></a>
<a name="what-stage-1-produces-arm-trajectories-from-wrist-camera-slam"></a>
<a name="what-this-repository-does-not-show"></a>
[Section-by-section experiment notes](EXPERIMENTS.md)
