# RadarFlowPose

Official implementation of **"RadarFlowPose: Vision-Inspired Coarse-to-Fine Skeleton Refinement with Flow Matching"**, accepted at **NeurIPS 2026**.

Radar-based 3D human pose estimation with a two-stage flow-matching (FM) model, evaluated on three public mmWave datasets against point-cloud baselines.

| Dataset | FM model          | Baseline         | Evaluation split                        |
| ------- | ----------------- | ---------------- | --------------------------------------- |
| REB3D   | 27-joint skeleton | PointTransformer | Validation split                        |
| MM-Fi   | 17-joint skeleton | PointTransformer | Validation split of the chosen protocol |
| mmBody  | 22-joint skeleton | P4Transformer    | Official test scenes                    |

The FM model has two stages:

- **Stage 1** encodes the radar sequence and predicts a coarse skeleton.
- **Stage 2** loads Stage 1, freezes it, and trains a flow-matching refiner on top of it.

Stage 2 always needs a trained Stage 1 checkpoint for the same dataset.

## Repository layout

```text
RadarPoseBenchmark/
├── configs/
│   ├── main.yaml            # checkpoints, model and training settings
│   └── datasets/            # one profile per dataset (data root, skeleton, splits)
│       ├── reb3d.yaml
│       ├── mmfi.yaml
│       └── mmbody.yaml
├── scripts/
│   ├── run_experiment.py    # single entry point for training and testing
│   ├── run.ps1              # Windows wrapper
│   ├── evaluate_predictions.py
│   └── collect_results.py
├── jobs/slurm_train.sh      # optional cluster submission script
├── src/radar_pose/          # data, models, training engine, metrics
└── vendor/p4transformer/    # P4Transformer and its PointNet++ CUDA extension
```

By default, datasets are read from `data/`, checkpoints are written to `checkpoints/`, and results to `runs/`. All three folders are created inside the project and are ignored by Git.

## 1. Installation

A Linux machine with an NVIDIA GPU and CUDA 12.1 is recommended.

With Conda:

```bash
conda env create -f environment.yml
conda activate radar-pose-benchmark
```

Or with pip:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The P4Transformer baseline (mmBody only) needs the PointNet++ CUDA extension. Build it on the machine that will run it:

```bash
cd vendor/p4transformer/modules
python setup.py install
cd ../../..
```

Rebuild it whenever Python, PyTorch, CUDA, or the machine changes. FM and PointTransformer do not need it.

## 2. Data preparation

Download the datasets from their official sources and place them under `data/`:

```text
data/
├── reb3d/
├── mmfi/
└── mmbody/
```

Alternatively, keep the data anywhere and either change `root` in `configs/datasets/<dataset>.yaml` or pass `--data-root /path/to/dataset` on the command line. Relative `root` values are resolved from the project root.

### REB3D

```text
data/reb3d/
├── env1/subjects/<subject>/aligned/<action>/   # one radar .h5 file and one skeleton .npy file
└── env2/subjects/<subject>/aligned/<action>/
```

Each action is one sequence. Every frame uses a 9-frame radar window (offsets −4…+4, frames outside the sequence are skipped), duplicate points are removed, and 256 points are sampled. Sequences keep their full length; each batch is padded to its longest sequence by repeating the final frame. The data are shuffled with seed 42 and split 90/10; the validation split is also used for testing. These settings are in `configs/datasets/reb3d.yaml`.

### MM-Fi

```text
data/mmfi/<environment>/<subject>/<action>/
├── ground_truth.npy
└── mmwave/frame001.bin, frame002.bin, ...
```

Choose the protocol and split in `configs/datasets/mmfi.yaml`:

```yaml
protocol:
  protocol: protocol3
  split_to_use: random_split # random_split | cross_scene_split | cross_subject_split | manual_split
```

The validation set of the chosen split is also used for testing.

### mmBody

```text
data/mmbody/
├── train/sequence_<id>/                 # calib.txt, radar/frame_<i>.npy, mesh/frame_<i>.npz
└── test/<scene>/sequence_<id>/
```

The split is set in `configs/datasets/mmbody.yaml`:

```yaml
split:
  train_sequence_ids: [0, 1, 2, ..., 18]
  validation:
    mode: window_ratio # random 95/5 split of training windows
    ratio: 0.05
    sequence_ids: [] # used when mode is sequence_ids
  test_scenes: all # all, one scene name, or a list such as [lab1, lab2]
  test_sequence_ids: [0, 1]
```

To hold out whole sequences for validation instead, set `mode: sequence_ids` and list them in `sequence_ids`.

The mmBody pipelines use different inputs on purpose:

- FM Stage 1: 50-frame windows with an overlap of 5.
- FM Stage 2: 250-frame windows with an overlap of 2, 128 radar points.
- P4Transformer: 5-frame clips, 1024 radar points, and the last frame of each clip as the target.

## 3. Running locally

Every experiment runs through `scripts/run_experiment.py`. Run commands from the project root.

### FM model

Train Stage 1, then Stage 2, then test:

```bash
python scripts/run_experiment.py --dataset reb3d --pipeline fm --stage stage1 --mode train
python scripts/run_experiment.py --dataset reb3d --pipeline fm --stage stage2 --mode train
python scripts/run_experiment.py --dataset reb3d --pipeline fm --stage stage2 --mode test
```

Replace `reb3d` with `mmfi` or `mmbody` for the other datasets. Stage 2 training automatically loads and freezes the Stage 1 checkpoint of the same dataset.

### Baselines

`--pipeline baseline` picks the baseline for the dataset (PointTransformer for REB3D and MM-Fi, P4Transformer for mmBody). Do not pass `--stage`.

```bash
python scripts/run_experiment.py --dataset mmfi --pipeline baseline --mode train
python scripts/run_experiment.py --dataset mmfi --pipeline baseline --mode test
```

### Useful options

| Option              | Purpose                                                      |
| ------------------- | ------------------------------------------------------------ |
| `--data-root PATH`  | Dataset location, overriding the dataset profile             |
| `--checkpoint PATH` | Checkpoint to load when testing, or to save to when training |
| `--config PATH`     | Use another main configuration file                          |
| `--dry-run`         | Print the resolved task without loading data                 |

Checkpoints are stored at the locations listed in `configs/main.yaml`:

```text
checkpoints/<dataset>/fm_stage1.pt
checkpoints/<dataset>/fm_stage2.pt
checkpoints/<dataset>/point_transformer.pt   # REB3D, MM-Fi
checkpoints/mmbody/p4transformer.pt
```

Training saves the best validation model there and in its run directory, replacing any earlier file at that location. Use `--checkpoint` to keep runs apart, or to test a downloaded checkpoint.

The number of FM integration steps used at test time is set per dataset under `inference` in `configs/main.yaml`. Batch sizes, epochs, and learning rates are under `training`; dataset-specific batch sizes are in `experiment_overrides` of each dataset profile.

### Windows

The PowerShell wrapper accepts the same options:

```powershell
.\scripts\run.ps1 -Pipeline fm -Dataset reb3d -Mode train -Stage stage1
.\scripts\run.ps1 -Pipeline baseline -Dataset mmbody -Mode test
```

## 4. Running on a cluster

The same command works on any GPU server or cluster. Copy the project and data to the machine, create the environment there (and build the P4Transformer extension if you need it), then submit `scripts/run_experiment.py` with your scheduler.

For Slurm, a ready-to-edit script is provided. Adjust the `#SBATCH` lines (partition, GPU, memory, time) and the environment name, then submit:

```bash
sbatch jobs/slurm_train.sh fm reb3d train stage1
sbatch jobs/slurm_train.sh fm reb3d train stage2
sbatch jobs/slurm_train.sh baseline mmbody test
```

Arguments are `PIPELINE DATASET [MODE] [STAGE]`, followed by any extra `run_experiment.py` options:

```bash
sbatch jobs/slurm_train.sh fm mmfi train stage1 --data-root /path/to/mmfi
```

Logs are written to `logs/`. For other schedulers (Kubernetes, PBS, LSF, …), run the same `python scripts/run_experiment.py ...` command inside the job and point `--data-root` and `--checkpoint` to the mounted storage.

## 5. Metrics and outputs

All pipelines share one metric implementation (`src/radar_pose/metrics`). Poses are made root-relative and reported in millimetres:

- MPJPE and PA-MPJPE
- PCK at the thresholds in `configs/main.yaml`, and normalised PCK AUC
- bone-length MAE and spatial-structure correlation
- velocity, acceleration, and jerk errors for sequence predictions

Each run writes:

```text
runs/<pipeline>/<dataset>/<stage-or-model>/<timestamp>/
├── resolved_config.yaml
├── metrics.json
├── best.pt               # training only
└── predictions.npz       # when evaluation.save_predictions is true
```

Re-evaluate saved predictions, or collect all results into one table:

```bash
python scripts/evaluate_predictions.py runs/<...>/predictions.npz --dataset mmbody
python scripts/collect_results.py runs --output runs/summary.csv
```

## Acknowledgements

The P4Transformer baseline in `vendor/p4transformer/` is based on the original P4Transformer implementation and its PointNet++ CUDA operators. Please also cite REB3D, MM-Fi, and mmBody if you use those datasets.
