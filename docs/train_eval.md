# Training and Evaluation

This document describes the training and evaluation scripts for Retrandrive. The runnable entry points live under `scripts/{training,evaluation,cache_dataset}/`.

The paper's three stages map to the code as follows:

| Paper stage | Code entry point |
| --- | --- |
| Stage 1 — VLA representation | `scripts/training/finetune_internvl_2B_single_node.sh` and `scripts/cache_dataset/cache_internvl_single_node.sh` (or the released VLM feature cache) |
| Stage 2 — Diffusion action expert | `AGENT=retrandrive_stage1` (autoregressive trajectory anchors and scorer), then `AGENT=retrandrive_stage2` (adds the DiT diffusion decoder) |
| Stage 3 — Diffusion-policy reinforcement | `AGENT=retrandrive_stage3_grpo` (DiffGRPO) |

The shell variables exposed by these scripts are limited to runtime essentials: data paths, output paths, checkpoint paths, split names, GPU/data-loader sizes, and optional Hydra overrides. Model behavior such as diffusion usage, scorer training, VLM cache format/name, hidden-state key, diffusion inference steps, and eval noise seed is controlled by the selected YAML config under `navsim/planning/script/config/`.

## Common Paths

Set the common paths before running any of the scripts below:

```bash
export NAVSIM_DEVKIT_ROOT=/path/to/Retrandrive
export OPENSCENE_DATA_ROOT=/path/to/openscene-v1.1
export NUPLAN_MAPS_ROOT=/path/to/maps
export NAVSIM_EXP_ROOT=/path/to/experiments
export NAVSIM_METRIC_CACHE_ROOT=/path/to/metric_cache_root
export PYTHON_BIN=/path/to/miniconda3/envs/retrandrive/bin/python
```

## Training

Cache train metrics for PDM score calculation (one-time):

```bash
python navsim/planning/script/run_train_metric_caching.py \
  cache.cache_path=$NAVSIM_METRIC_CACHE_ROOT/ipad_metric_cache
```

Training loads its train metric cache from
`$NAVSIM_METRIC_CACHE_ROOT/$NAVSIM_TRAIN_METRIC_CACHE_NAME` (the name defaults to
`ipad_metric_cache`), so keep the cache directory and these variables consistent. If you cache to
Hydra's default `${NAVSIM_EXP_ROOT}/train_metric_cache` instead, set `NAVSIM_METRIC_CACHE_ROOT` to
`${NAVSIM_EXP_ROOT}` and `NAVSIM_TRAIN_METRIC_CACHE_NAME=train_metric_cache` for training.

### Stage 1 — VLA representation (VLM finetuning and feature cache)

VLM finetuning follows the RecogDrive-style InternVL finetuning pipeline. As described in [install.md](install.md), the optional packages (FlashAttention, `deepspeed`, `datasets`, `decord`, `imageio`) are only required for reproducing this VLM finetuning stage. If you only use released VLM features, train the Retrandrive action expert, or evaluate Retrandrive, the optional installation steps can be skipped.

Most users do **not** need to finetune the VLM themselves. We recommend, in order of preference:

1. **Use the released VLM feature cache** (recommended). Download from [Hugging Face](https://huggingface.co/datasets/AFARI-Research/Retrandrive-VLM-Feature-Cache/tree/main) and point `retrandrive_stage2` training / evaluation at it via `VLM_FEATURE_CACHE_PATH`.
2. **Build your own cache from RecogDrive's released weights**. Run `scripts/cache_dataset/cache_internvl_single_node.sh` with `MODEL_PATH` set to the official RecogDrive VLM [checkpoint](https://huggingface.co/owl10/ReCogDrive-VLM-2B).
3. **Finetune the VLM from scratch** (only if you want to deviate from the released recipe).

VLM finetuning typically requires multi-node or multi-GPU setups. We ran our experiments using 8x A800 80GB GPUs on a single node. To start the single-node training, run:

```bash
bash scripts/training/finetune_internvl_2B_single_node.sh
```

To test direct trajectory prediction from the VLM agent:

```bash
bash scripts/evaluation/run_internvl_agent_pdm_score_evaluation.sh
```

To cache VLM `last_hidden_state` features for Retrandrive training:

```bash
bash scripts/cache_dataset/cache_internvl_single_node.sh
```

### Stage 2 — Diffusion action expert

The diffusion action expert is trained with two consecutive agent configs: `AGENT=retrandrive_stage1` trains the autoregressive trajectory-anchor head and scorer, and `AGENT=retrandrive_stage2` loads that checkpoint and adds the Diffusion Transformer decoder.

Train code config `retrandrive_stage1` (`navtrainval`):

```bash
AGENT=retrandrive_stage1 \
EXPERIMENT_NAME=stage1_trainval \
TRAIN_TEST_SPLIT=navtrainval \
GPUS_PER_NODE=8 \
bash scripts/training/train_retrandrive.sh
```

Train code config `retrandrive_stage2` from a `retrandrive_stage1` checkpoint (`navtrainval`):

```bash
AGENT=retrandrive_stage2 \
EXPERIMENT_NAME=stage2_trainval \
TRAIN_TEST_SPLIT=navtrainval \
TRAIN_PRETRAIN_CKPT_PATH=/path/to/stage1_trainval.ckpt \
VLM_FEATURE_CACHE_PATH=/path/to/navtrain_vlm_feature_cache \
GPUS_PER_NODE=8 \
bash scripts/training/train_retrandrive.sh
```

To train on `navtrain` only, change `TRAIN_TEST_SPLIT=navtrain` and pick a matching `EXPERIMENT_NAME`. For `retrandrive_stage2`, also point `TRAIN_PRETRAIN_CKPT_PATH` at a `retrandrive_stage1` checkpoint trained on the same split.

### Stage 3 — Diffusion-policy reinforcement

Stage 3 (`AGENT=retrandrive_stage3_grpo`) fine-tunes the diffusion decoder from a Stage-2 checkpoint with DiffGRPO. Its binary transition reward compares each rollout with the frozen Stage-2 deployment on the previous observation frame, read from an EC reference cache. Build that cache once from the frozen Stage-2 checkpoint on `navtrain` (use a fresh directory per checkpoint so references cannot mix):

```bash
CHECKPOINT_SHA256=$(sha256sum /path/to/stage2.ckpt | awk '{print $1}')

AGENT=retrandrive_stage2 \
EXPERIMENT_NAME=stage2_ec_reference_cache \
TRAIN_TEST_SPLIT=navtrain \
CHECKPOINT_PATH=/path/to/stage2.ckpt \
METRIC_CACHE_PATH=$NAVSIM_METRIC_CACHE_ROOT/ipad_metric_cache \
VLM_FEATURE_CACHE_PATH=/path/to/navtrain_vlm_feature_cache \
EVAL_EXTRA_OVERRIDES="train_metric_cache=true oracle_diagnostic=true ++reference_cache_path=/path/to/ec_reference_cache/stage2_navtrain ++reference_checkpoint_sha256=${CHECKPOINT_SHA256}" \
GPUS_PER_NODE=8 \
bash scripts/evaluation/run_retrandrive_pdm_score_evaluation.sh
```

Then train Stage 3 from the Stage-2 checkpoint:

```bash
AGENT=retrandrive_stage3_grpo \
EXPERIMENT_NAME=stage3_trainval \
TRAIN_TEST_SPLIT=navtrainval \
TRAIN_PRETRAIN_CKPT_PATH=/path/to/stage2.ckpt \
VLM_FEATURE_CACHE_PATH=/path/to/navtrain_vlm_feature_cache \
NAVSIM_EC_REFERENCE_CACHE=/path/to/ec_reference_cache/stage2_navtrain \
GPUS_PER_NODE=8 \
bash scripts/training/train_retrandrive.sh
```

## Evaluation

Cache the navtest PDM metrics before the first evaluation (one-time cost; the cache is reused by every subsequent eval run):

```
bash scripts/evaluation/run_metric_caching.sh
```

Run PDM evaluation (`navtest`):

```bash
CHECKPOINT_PATH=/path/to/stage2.ckpt \
AGENT=retrandrive_stage2 \
EXPERIMENT_NAME=stage2_navtest \
TRAIN_TEST_SPLIT=navtest \
METRIC_CACHE_PATH=$NAVSIM_METRIC_CACHE_ROOT/metric_cache \
VLM_FEATURE_CACHE_PATH=/path/to/navtest_vlm_feature_cache \
GPUS_PER_NODE=8 \
bash scripts/evaluation/run_retrandrive_pdm_score_evaluation.sh
```

When evaluating a Stage-3 checkpoint, pass `AGENT=retrandrive_stage3_grpo`. The released
checkpoint (`retrandrive_stage3.ckpt`) is a Stage-3 checkpoint and is available at
[Hugging Face](https://huggingface.co/AFARI-Research/ReTranDrive/tree/main) and
[ModelScope](https://modelscope.cn/models/AFARI/ReTranDrive).

## Visualization

Retrandrive ships two complementary visualization paths under `navsim/evaluate/`:

- **Model-trajectory rendering** — `navsim/evaluate/render_top1_from_detail.py` takes a `proposal_top1/detail.json` written by the eval pipeline and produces BEV + front-camera figures (and, optionally, a BEV GIF with future GT agents) for a single token.
- **GT-only BEV GIFs** — `navsim/evaluate/render_gt_gif_from_tokens.py` is a CLI/API renderer that writes a green-trajectory GT GIF for any `(token, log_name)` pair.

A walkthrough of the lower-level plotting primitives (`navsim/visualization/*.py`) and how to stitch them into custom figures or GIFs lives in [`tutorial/tutorial_visualization.ipynb`](../tutorial/tutorial_visualization.ipynb).

## Extra Overrides

For uncommon changes, pass Hydra overrides through one of the extra override variables instead of adding new shell variables:

```bash
TRAIN_EXTRA_OVERRIDES='agent.config.some_training_option=value'
EVAL_EXTRA_OVERRIDES='agent.config.some_eval_option=value'
```

## Runtime Variables

- `NAVSIM_DEVKIT_ROOT`: repository root.
- `OPENSCENE_DATA_ROOT`: OpenScene/NAVSIM data root.
- `NUPLAN_MAPS_ROOT`: nuPlan map root.
- `NAVSIM_EXP_ROOT`: experiment output root.
- `NAVSIM_METRIC_CACHE_ROOT`: metric cache root.
- `PYTHON_BIN`: Python executable used by the scripts.
- `AGENT`: selected Hydra agent config, for example `retrandrive_stage2`.
- `EXPERIMENT_NAME`: experiment or evaluation output name.
- `TRAIN_TEST_SPLIT`: dataset split, for example `navtrainval`, `navtrain` or `navtest`.
- `TRAIN_PRETRAIN_CKPT_PATH`: checkpoint used to initialize a training run (`retrandrive_stage1` checkpoint for `retrandrive_stage2`; `retrandrive_stage2` checkpoint for `retrandrive_stage3_grpo`).
- `CHECKPOINT_PATH`: checkpoint used for evaluation.
- `METRIC_CACHE_PATH`: metric cache used for PDM evaluation (or the train metric cache when building the Stage-3 EC reference cache).
- `NAVSIM_TRAIN_METRIC_CACHE_NAME`: directory name of the train metric cache under `NAVSIM_METRIC_CACHE_ROOT` (default `ipad_metric_cache`).
- `VLM_FEATURE_CACHE_PATH`: VLM feature cache directory.
- `NAVSIM_EC_REFERENCE_CACHE`: frozen Stage-2 EC reference cache directory required by Stage 3 training.
- `GPUS_PER_NODE`: number of local GPUs used by the script.
- `TRAIN_EXTRA_OVERRIDES`: extra Hydra overrides for training.
- `EVAL_EXTRA_OVERRIDES`: extra Hydra overrides for evaluation.
