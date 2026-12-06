# Joint error at checkpoint 300,000

[The 798 arm-level observations](cube_k30.csv) allow the published 30-step scores to be recalculated with Python 3. From the repository root run `python3 report/reproduce_tables.py`. The file identifies each of 399 anchors by a pseudonym and pairs its left and right arm. The 399 anchors came from 57 segments. It contains derived errors in degrees and the binary ground-truth tool-displacement mask.

For one anchor and arm, the original evaluator compared predicted and demonstrated joint **displacements**, averaged their absolute differences over the six arm joints, and converted radians to degrees. The hold-still comparator used zero predicted displacement. Neither jaw channel entered the calculation. The population score is the **median of those per-arm means**. The moving subset uses demonstrated 3-D TCP displacement of at least 20 mm at step 30, including for the comparisons at shorter horizons. The mask is identical for the policy and the hold-still comparator.

| Step 30 population | Arms | Median policy error (°) | Median hold-still error (°) |
|---|---:|---:|---:|
| All | 798 | 0.968635 | 0.505727 |
| Moving TCP | 187 (103 left, 84 right) | 6.590289 | 8.675366 |

The source was checked in `evaluation/c8old_mac_eval.py` (joint selection at line 26, displacement at 60, within-arm mean at 68, motion mask at 77 and population medians at 82 and 86–91). A separate calculation using archived predictions and references reproduced the full and motion-filtered policy and baseline scores at steps 1, 4, 8, 16 and 30. The CSV contains the step-30 arm-level errors from that calculation. The public [checkpoint JSON](../../results/eval/300000.json) contains the summaries for all five horizons. Each checkpoint was evaluated on the same anchor design.

[Project README](../../README.md) · [Paper](../report_en.pdf)
