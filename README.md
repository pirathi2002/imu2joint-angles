# imu2joint-angles

Estimating upper-limb joint angles directly from (virtual) inertial measurement unit signals with
deep learning, and measuring how accuracy depends on **how many sensors are worn and where**, and
how well models cope when **sensors drop out or are misplaced** at test time.

## Motivation

Optical motion capture is the reference method for joint kinematics, but it is tied to a
laboratory. Wearable IMUs could make joint-angle measurement possible in clinics and at home, for
example to follow rehabilitation after shoulder or elbow surgery. For that to be practical, the
sensor set must be small, results must not depend on perfect sensor placement, and the estimate
should degrade gracefully when a sensor fails or is removed. This project studies those three
questions in a controlled setting. It uses simulated IMU data, so it is a methods study, not a
clinical validation.

## What is done

1. **Data.** Optical motion capture from the CMU Graphics Lab Motion Capture Database (ASF/AMC
   skeleton fits). 128 trials from 28 CMU subject IDs, chosen for upper-limb activity: everyday
   tasks (drinking, washing windows, sweeping, chopping, sewing), gestures and conversation,
   manual work (hammer, saw, wrench), sports (boxing, basketball, golf, throwing) and dance.
   The trial list is in `src/imu2ja/cmu.py` (`TRIALS`).
2. **Virtual IMUs.** Forward kinematics of the mocap skeleton gives segment orientations and
   positions. These are low-pass filtered (2nd-order zero-phase Butterworth, 10 Hz), resampled to
   60 Hz, and converted into body-frame signals for five sensors:

   | Code | Sensor | Segment / location |
   |---|---|---|
   | P | pelvis | sacrum, 10 cm posterior to the root joint |
   | T | thorax | sternum, 10 cm anterior to the thorax segment midpoint |
   | U | upper arm | lateral mid-humerus, 4 cm off the bone axis |
   | F | forearm | dorsal distal forearm (80 % of the radius), 3 cm off the axis; rotates with forearm pronation |
   | H | hand | back of the hand, 2 cm off the axis |

   Gyroscope = segment angular velocity in the sensor frame. Accelerometer = specific force
   `R^T (a - g)` at the sensor location, computed exactly from the reference-point acceleration
   plus the rigid-body lever-arm terms `alpha x r + w x (w x r)`. Each sequence gets white noise
   (gyro 0.6 deg/s, accel 0.05 m/s^2, 1 sigma) and a constant bias (gyro 0.5 deg/s, accel
   0.10 m/s^2, 1 sigma). Because the lever-arm form is exact, any mounting rotation or position
   offset can be simulated on the fly without differentiating trajectories again. The left arm is
   used as a second sample by mirroring the whole skeleton about the sagittal plane, which keeps
   it a proper rigid motion.
3. **Ground-truth joint angles** (5 DOF, degrees) come from the mocap skeleton:
   - shoulder (thoracohumeral, so clavicle motion is included): flexion(+)/extension,
     abduction(+)/adduction, internal(+)/external rotation;
   - elbow flexion;
   - forearm pronation(+)/supination.

   Convention: joint rotation `R = A_p^T G_p^T G_c A_c`, expressed in ISB-style axes
   (X anterior, Y superior, Z right) and decomposed as intrinsic **Z-X-Y** Euler angles
   (flexion, then ab/adduction, then axial rotation). Neutral (all zero) means the arm hangs at the
   side with the elbow extended and the palm facing the thigh. Z-X-Y is singular when the humerus
   points straight sideways (|abduction| = 90 deg). About 1 % of frames have |abduction| > 75 deg,
   so the RMS **geodesic** error of the full shoulder orientation, which does not depend on the
   angle convention, is reported as well. Unit tests check the signs on hand-built poses.
4. **Subject-wise split with identity check.** CMU subject IDs are capture sessions, so the same
   person can appear under more than one ID. Subjects whose skeleton bone lengths agree within 1 %
   are merged into one identity group (this merges IDs 18/20 and 19/21, the same two performers).
   The split is made over the 26 groups (fixed seed): 6 test groups, 4 validation groups and
   16 training groups, giving 17 train / 5 validation / 6 test subject IDs. No test performer
   appears in training. One sequence (subject 26, trial 7, left arm) is excluded by a fixed
   quality rule: more than half of its frames have |pronation| > 100 deg, which comes from a
   ~180 deg flip of the CMU wrist segment.
5. **Models** (sequence-to-sequence, one angle vector per 60 Hz sample):
   - *Ridge regression* on lagged features: 9 lags within +-0.53 s plus local mean and SD
     (0.55 s window) of each standardised channel. The regularisation strength is chosen on the
     validation subjects.
   - *TCN*: non-causal dilated residual 1D CNN, 64 channels, kernel 5, dilations 1-16, receptive
     field 125 samples (2.1 s), about 127 k parameters.
   - *bi-LSTM*: 2 layers, 64 hidden units per direction, about 169 k parameters (all-sensor
     configuration only, as a second deep model).

   Deep models are trained on random 128-sample windows (batch 64, AdamW, one-cycle learning
   rate 2e-3, 1500 steps by default). Sensor noise is drawn again for every batch. The checkpoint
   with the lowest validation RMSE is kept. Each sensor's six channels are standardised, and a
   presence flag per sensor is added as an extra input channel.
6. **Experiments** (3 seeds each; a seed sets initialisation, batch sampling and noise, and the
   test-noise draw):
   - *Sensor configuration*: ridge regression for all 31 non-empty sensor subsets, and a
     dedicated TCN for 16 chosen subsets (each single sensor, arm and arm+trunk pairs and
     triples, the 4-sensor sets and all five sensors; all 31 with `--tcn-subsets all`).
   - *Sensor dropout*: all-sensor TCNs trained with or without sensor-dropout augmentation
     (each sensor dropped with p = 0.3 per window, at least one kept; a dropped sensor is set to
     zero and its presence flag to 0). Both are evaluated with every one of the 31 possible sets
     of remaining sensors and compared with the dedicated models.
   - *Misplacement*: every sensor's mounting is rotated by 10/20/30/45 deg about random axes, or
     its position is shifted by 2/4/6 cm in random directions. This is applied to the test data
     only. Three all-sensor TCNs are compared: no augmentation, sensor-dropout augmentation, and
     placement augmentation (random rotations up to 30 deg and shifts up to 3 cm during training).
   - Metrics are pooled over all test frames: per-DOF RMSE (deg), Pearson r, and the shoulder
     geodesic RMS error.

## Results

<!-- RESULTS -->

*Results have not been filled in yet. They are produced by `scripts/run_all.py` and written to
`results/`:*

| File | Content |
|---|---|
| `results/summary_models_all_sensors.csv` | ridge vs TCN vs bi-LSTM, all five sensors, mean ± SD over seeds |
| `results/summary_sensor_subsets.csv` | per-subset RMSE per DOF, ridge and TCN |
| `results/summary_dropout.csv` | RMSE vs number of sensors available at test, with/without dropout training |
| `results/summary_placement.csv` | RMSE vs mounting rotation / position shift |
| `results/*_subsets.csv`, `dropout_robustness.csv`, `placement_robustness.csv`, `lstm_full.csv` | per-seed raw results |
| `results/dataset_summary.csv`, `results/split.json` | dataset statistics and the subject split |
| `results/figures/rmse_vs_n_sensors.png` | accuracy vs number of sensors |
| `results/figures/per_dof_rmse_heatmap.png`, `per_dof_rmse_all_sensors.png` | per-DOF errors |
| `results/figures/dropout_robustness.png`, `placement_robustness.png` | robustness |
| `results/figures/example_trace.png` | predicted vs true angles on a median-length test sequence |

## Limitations

- **Virtual IMUs are not real IMUs.** The signals come from a rigid-segment skeleton fitted to
  markers. Soft-tissue artefact, sensor-to-skin motion, magnetometers, temperature drift,
  saturation and timing jitter are not modelled, and noise and bias come from a simple Gaussian
  model. Errors on real sensors are expected to be higher.
- **The ground truth is a mocap skeleton, not ISB anatomical frames.** Segment axes come from
  the CMU skeleton fit and not from bony landmarks, the scapula is not modelled, and the hand and
  wrist markers are sparse (wrist angles are left out for this reason). Absolute angle values
  are therefore not comparable with clinical ISB-based measurements. Relative comparisons between
  sensor configurations are the intended output.
- **Small, heterogeneous cohort.** The test set has 6 performers and one fixed split. The SD
  across seeds covers training randomness and noise but not variation between splits. The
  activities are mostly healthy-adult everyday and sports motions, not patient movement.
- Simulated misplacement uses random directions. Real misplacement is systematic (for example
  a sensor sliding along the segment), and calibration-based alignment methods are not studied.
- The models are non-causal (they use ±1 s of context), so they suit offline analysis, not
  real-time feedback.

## Reproducing

One command runs the whole pipeline: download, virtual-IMU synthesis, training, evaluation,
tables and figures.

```bash
pip install -r requirements.txt
python scripts/run_all.py                     # add --data-dir /content/data on Colab
python -m pytest -q                           # unit tests: IMU synthesis, rotations, joint angles
```

- Expected runtime on a single T4 or GTX 1650-class GPU: about 45-60 min, of which about
  10 min is the ~260 MB download from mocap.cs.cmu.edu. `--tcn-subsets all` adds roughly 20 min.
  CUDA is detected automatically, and CPU also works but is much slower.
- `python scripts/run_all.py --smoke` runs a tiny end-to-end check (6 trials truncated to
  400 frames, 5 training steps, 1 seed, CPU, about 15 s plus an ~8 MB download). It writes to
  `data/smoke/` and `results_smoke/`, and its numbers mean nothing.
- `--stages` runs part of the pipeline (`download build ridge tcn robust lstm figures`).
- Google Colab: open `colab/run_colab.ipynb`, select a T4 GPU and run all cells. The last cell
  downloads `results.zip`.

Code layout:

```
src/imu2ja/cmu.py          trial list, download, ASF/AMC parser, forward kinematics
src/imu2ja/processing.py   filtering, mirroring, sensor placement, joint-angle definitions
src/imu2ja/imu.py          virtual IMU synthesis (numpy + batched torch), noise model
src/imu2ja/rotations.py    rotation utilities
src/imu2ja/dataset.py      dataset build/load, identity grouping, subject-wise split
src/imu2ja/models.py       ridge features, TCN, bi-LSTM
src/imu2ja/train.py        training/evaluation engine, metrics, augmentation
src/imu2ja/experiments.py  experiment stages (CSV outputs)
src/imu2ja/figures.py      summary tables and figures
scripts/run_all.py         single entry point
tests/                     pytest unit tests
colab/run_colab.ipynb      Colab notebook
```

## Data licence and credit

Motion data: CMU Graphics Lab Motion Capture Database, http://mocap.cs.cmu.edu/. The database
was created with funding from NSF EIA-0196217. The CMU site allows free use of the data
(including inside commercial products, but not resale of the data itself) and asks for this
acknowledgement. The data is downloaded by the script and is not redistributed in this
repository.

## Related work

- Direct Conversion of Inertial Measurement Unit Data to Joint Angles in the Upper Limb Using
  Deep Learning: The Influence of Sensor Number and Placement. *IEEE Sensors Journal*, 2026.
  This project follows the same question (sensor number and placement) on public data, using
  virtual sensors, and adds test-time sensor dropout and misplacement.

## Licence

Code: MIT (see `LICENSE`).
