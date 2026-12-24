<div align="center">
<h3>ReTranDrive: A Reinforced Transition-Aware Framework for Vision-Language-Action Autonomous Driving</h3>

Rongjing Wang<sup>1,2</sup>, Ji Song<sup>2✉</sup>, Hao Chen<sup>2</sup>, Yanghui Lin<sup>2</sup>,<br>
Liang Zheng<sup>2</sup>, Chong Zhao<sup>2</sup>, Feiyang Tan<sup>2</sup>

<sup>1</sup>East China University of Science and Technology, China<br>
<sup>2</sup>Afari Intelligent Drive, China

Project Leader. ✉ Corresponding author (songji@qianli-drive.com).

International Conference on Learning Representations (ICLR) 2027

[![arXiv](https://img.shields.io/badge/arXiv-2612.38559-B31B1B.svg)](https://arxiv.org/abs/2612.38559)
</div>

The official implementation of **ReTranDrive**, a reinforced transition-aware framework for
vision-language-action autonomous driving. ReTranDrive shifts the planning objective from
single-step planning quality to sequential execution coherence: instead of scoring a plan against
the current observation alone, it scores a plan against the plan committed a step earlier over
their overlapping horizon, realized as a differentiable coherence term during imitation and as a
simulator-verifiable transition reward during reinforcement.

## News

* `[2026/12/23]` Our paper was released on [arXiv](https://arxiv.org/abs/2612.38559).
* `[2026/12/22]` Model weights were released at [Hugging Face](https://huggingface.co/AFARI-Research/ReTranDrive/tree/main) and [ModelScope](https://modelscope.cn/models/AFARI/ReTranDrive).
* `[2026/12/17]` ReTranDrive was accepted to ICLR 2027.

## Method

ReTranDrive pairs a VLA-conditioned diffusion planner with a three-stage training scheme:

* **Stage 1 — VLA representation.** A driving-adapted vision-language model is fine-tuned once
  and then frozen, supplying scene-level semantic priors through its hidden states, which are
  cached alongside visual-backbone features and the ego-status embedding to form the planning
  context.
* **Stage 2 — Diffusion action expert.** An autoregressive module emits trajectory anchors that a
  Diffusion Transformer refines in residual space, trained with the imitation objective plus a
  differentiable coherence term that regularizes adjacent plans over their shared horizon.
* **Stage 3 — Diffusion-policy reinforcement.** The diffusion decoder is fine-tuned by
  group-relative policy optimization against a composite simulator reward that includes a binary
  reference-based transition reward comparing the current plan with the frozen Stage-2 plan.
  Inconsistency is charged asymmetrically to the current decision through a stop-gradient on the
  reference.

<img src="assets/overview.png" width="100%" alt="Overview of ReTranDrive">

**Overview of ReTranDrive.** Stage 1 (VLA representation), Stage 2 (diffusion action expert),
and Stage 3 (diffusion-policy reinforcement).

## Pretrained weights

The Stage-3 checkpoint (PDMS 94.40 on navtest) is released. It is distributed via
Hugging Face at [AFARI-Research/ReTranDrive](https://huggingface.co/AFARI-Research/ReTranDrive/tree/main)
and ModelScope at [AFARI/ReTranDrive](https://modelscope.cn/models/AFARI/ReTranDrive), and is not
tracked in this repository — see
[`Checkpoint/README.md`](Checkpoint/README.md). Pass it to the evaluation script through
`CHECKPOINT_PATH` with `AGENT=retrandrive_stage3_grpo` as described in
[`docs/train_eval.md`](docs/train_eval.md).

Most users do not need to finetune the VLM: the released VLM hidden-state feature cache is
available at [Hugging Face](https://huggingface.co/datasets/AFARI-Research/Retrandrive-VLM-Feature-Cache/tree/main).

The released checkpoint was trained on the NAVSIM / OpenScene dataset and is therefore
distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for
academic and non-commercial research use only.

## Getting Started

- [Preparation of the ReTranDrive environment](docs/install.md)
- [Training and evaluation](docs/train_eval.md)

## Citation

If this repository is useful for your research, please cite:

```bibtex
@inproceedings{wang2027retrandrive,
  title         = {ReTranDrive: A Reinforced Transition-Aware Framework for Vision-Language-Action Autonomous Driving},
  author        = {Rongjing Wang and Ji Song and Hao Chen and Yanghui Lin and Liang Zheng and Chong Zhao and Feiyang Tan},
  booktitle     = {ICLR},
  year          = {2027},
  eprint        = {2612.38559},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.38559}
}
```

## Acknowledgement

We thank the [NAVSIM](https://github.com/autonomousvision/navsim) benchmark team and the broader
autonomous driving research community for releasing datasets, evaluation tools, and strong open
baselines that make this line of research possible.

We also acknowledge inspiring prior projects including [ReCogDrive](https://github.com/xiaomi-research/recogdrive) and [DrivoR](https://github.com/valeoai/DrivoR/).

## License

The source code in this repository is released under the [Apache License 2.0](LICENSE).

**Model weights are released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and are for
academic and non-commercial research use only.** They were trained on the NAVSIM / OpenScene
dataset and therefore inherit its non-commercial terms.

The vendored projects under this repository retain their upstream licenses. See [NOTICE](NOTICE)
for the full attribution list.
