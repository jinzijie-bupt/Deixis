# Deixis: Following Counterfactual Robot Instructions through Two Points

[Zijie Jin](https://jinzijie-bupt.github.io/)<sup>1</sup>, Shuai Zhao<sup>1,†</sup>, Chaomin Huang<sup>2</sup>, Haoran Tao<sup>3</sup>, Tianchi Xu<sup>4</sup>, Changyue Shi<sup>2</sup>, Yufeng Zhang<sup>5</sup>, Jianguo Qiu<sup>2</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications · <sup>2</sup>Peking University · <sup>3</sup>Institute of Automation, Chinese Academy of Sciences · <sup>4</sup>Tsinghua University · <sup>5</sup>Tencent · <sup>†</sup>Corresponding author

[jinzijie@bupt.edu.cn](mailto:jinzijie@bupt.edu.cn) · [zhaoshuaiby@bupt.edu.cn](mailto:zhaoshuaiby@bupt.edu.cn)

[![Paper](https://img.shields.io/badge/arXiv-2612.46275-b31b1b)](https://arxiv.org/abs/2612.46275)
[![Homepage](https://img.shields.io/badge/Homepage-Project-1f4e9a)](https://jinzijie-bupt.github.io/Deixis/)
[![Models](https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d)](https://huggingface.co/collections/jinzijie-bupt/deixis-6b335a2e0444e0ac9a098ce0)
[![Data](https://img.shields.io/badge/Hugging%20Face-Data-ffcc4d)](https://huggingface.co/datasets/jinzijie-bupt/Deixis)
[![License](https://img.shields.io/badge/Code-Apache%202.0-blue)](LICENSE)

<p align="center"><img src="docs/static/images/teaser.png" width="560" alt="Two instructions in the same scene lead to different pick points and robot trajectories."></p>

Fine-tuned VLA policies often ignore the instruction once the scene looks familiar. Ask for the ramekin where the robot was trained to move the black bowl, and it still moves the bowl.

Deixis splits the problem in two. A small vision-language model (Qwen3-VL-4B) reads the instruction and marks two points on the camera image, one on the object to pick and one where it goes. The policy, X-VLA or π0.5, gets a fixed prompt and follows the points. To handle a new kind of instruction such as negation, we retrain the pointer and leave the policy as it is.

## Results

Test episodes, in %.

| | CF-Spatial | Wrong object | CF-Object | Negation | VLABench CF |
|---|---:|---:|---:|---:|---:|
| X-VLA, fine-tuned | 7.1 | 54.4 | 0.0 | 0.3 | 11.3 |
| X-VLA + Deixis | 53.0 | 4.3 | 23.3 | 83.1 | 11.4 |
| π0.5, fine-tuned | 20.0 | 56.2 | 16.7 | 0.3 | 9.4 |
| π0.5 + Deixis | 61.4 | 8.4 | 35.9 | 80.2 | 14.3 |

"Wrong object" is the share of CF-Spatial episodes that end with another object at the goal. On VLABench, X-VLA with Deixis grasps the right object more often but completes about as many tasks, and it loses success on the original instructions. Table 1 of the paper has the full results.

## Installation

```sh
git clone https://github.com/jinzijie-bupt/Deixis
cd Deixis
pip install -e .
pip install -r requirements/pointer.txt
```

This is enough to run the pointer (Python 3.11 or 3.12, one CUDA GPU). The policies and simulators need their own environments, listed in [REPRODUCTION.md](REPRODUCTION.md).

## Quick start

```sh
python scripts/point.py docs/static/images/ramekin.webp \
    "pick up the ramekin and place it on the plate" --overlay points.png
```

This downloads `deixis-pointer-base`, prints the two points in pixels and draws them on the image (magenta for pick, cyan for place). Use `--model` for another checkpoint. Raw LIBERO frames are upside down, so rotate them by 180° first.

## Models

We release seed 0 of each model.

| Checkpoint | Backbone | Use | License |
|---|---|---|---|
| [deixis-pointer-base](https://huggingface.co/jinzijie-bupt/deixis-pointer-base) | Qwen3-VL-4B | Pick and place on LIBERO | Apache-2.0 |
| [deixis-pointer-negation](https://huggingface.co/jinzijie-bupt/deixis-pointer-negation) | Qwen3-VL-4B | Negated descriptions with wording augmentation | Apache-2.0 |
| [deixis-pointer-multilingual](https://huggingface.co/jinzijie-bupt/deixis-pointer-multilingual) | Qwen3-VL-4B | English, Chinese, Spanish and German | Apache-2.0 |
| [deixis-pointer-three-bowls](https://huggingface.co/jinzijie-bupt/deixis-pointer-three-bowls) | Qwen3-VL-4B | Resolve descriptions among three bowls | Apache-2.0 |
| [deixis-pointer-vlabench](https://huggingface.co/jinzijie-bupt/deixis-pointer-vlabench) | Qwen3-VL-4B | VLABench objects and destinations | Apache-2.0 |
| [deixis-xvla-libero](https://huggingface.co/jinzijie-bupt/deixis-xvla-libero) | X-VLA | LIBERO with points | Apache-2.0 |
| [deixis-pi05-libero](https://huggingface.co/jinzijie-bupt/deixis-pi05-libero) | π0.5 | LIBERO with points | Gemma |
| [deixis-baseline-xvla-libero](https://huggingface.co/jinzijie-bupt/deixis-baseline-xvla-libero) | X-VLA | LIBERO instruction baseline | Apache-2.0 |
| [deixis-baseline-pi05-libero](https://huggingface.co/jinzijie-bupt/deixis-baseline-pi05-libero) | π0.5 | LIBERO instruction baseline | Gemma |
| [deixis-xvla-vlabench](https://huggingface.co/jinzijie-bupt/deixis-xvla-vlabench) | X-VLA | VLABench with points | Apache-2.0 |
| [deixis-pi05-vlabench](https://huggingface.co/jinzijie-bupt/deixis-pi05-vlabench) | π0.5 | VLABench with points | Gemma |
| [deixis-baseline-xvla-vlabench](https://huggingface.co/jinzijie-bupt/deixis-baseline-xvla-vlabench) | X-VLA | VLABench instruction baseline | Apache-2.0 |
| [deixis-baseline-pi05-vlabench](https://huggingface.co/jinzijie-bupt/deixis-baseline-pi05-vlabench) | π0.5 | VLABench instruction baseline | Gemma |

## Data

The [dataset](https://huggingface.co/datasets/jinzijie-bupt/Deixis) has per-episode results, pointer predictions, our negation and three-bowl test sets, and the training configurations.

## Training and evaluation

```sh
python scripts/train_pointer.py --help
python scripts/train_xvla.py --help
python scripts/train_pi05.py --help
python scripts/eval_libero_cf.py --help
```

[REPRODUCTION.md](REPRODUCTION.md) gives the full commands, input formats and software versions.

To recompute the numbers in the paper from the released episodes (CPU only, a minute or two):

```sh
pip install -e ".[download]"
python reproduce/check_numbers.py --download
```

## Code layout

```
deixis/      pointer, point-conditioned inputs and scoring
scripts/     entry points for training, evaluation and single-image pointing
src/         training and simulator code for each policy and benchmark
reproduce/   paper tables and figures from the released episodes
tests/
```

## License

The code, pointers and X-VLA policies use Apache-2.0. All π0.5 policies are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The benchmark-derived data use MIT.

## Citation

```bibtex
@article{jin2026deixis,
  title     = {Deixis: Following Counterfactual Robot Instructions through Two Points},
  author    = {Zijie Jin and Shuai Zhao and Chaomin Huang and Haoran Tao and Tianchi Xu and Changyue Shi and Yufeng Zhang and Jianguo Qiu},
  journal   = {arXiv preprint arXiv:2612.46275},
  year      = {2026}
}
```
