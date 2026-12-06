<div align="center">

# MedChain-R1: Think Before You Locate

### Clinical Chain-of-Thought Supervision for Sequential Medical Image Grounding

Adinath Madhavrao Dukre<sup>\*</sup>, Govinda Kolli<sup>\*</sup>, Yifan Lu, Ziyun Zou, Azmine Toushik Wasi, Sara Atito, Behzad Bozorgtabar, Dwarikanath Mahapatra, Muhammad Awais, Imran Razzak

<sup>\*</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2611.00041-b31b1b.svg)](https://arxiv.org/abs/2611.00041)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://genmilab.github.io/MedChain-R1/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-MedChain--R1-ffc107.svg)](https://huggingface.co/adidukrembzuai/MedChain-R1-9B)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-MedChain-ffc107.svg)](https://huggingface.co/datasets/adidukrembzuai/MedChain-R1-data)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

<img src="assets/overview.png" width="95%" alt="MedChain-R1 overview">

</div>

**(a)** The eight MedSG-Bench tasks, grouped into image difference grounding (IDG) and image consistency grounding (ICG). **(b)** A registered-difference example: zero-shot Qwen3.5 and MedSeq-Grounder return imprecise boxes, whereas MedChain-R1 first identifies the new nodule and then localizes it. **(c)** MedSG-Bench mIoU and Acc@0.5 of MedSeq-Grounder (7B) and MedChain-R1 at 4B, 9B and 27B.

## News

- **[2026-12]** MedChain-R1-4B, MedChain-R1-9B and MedChain-R1-27B checkpoints, the MedChain annotations, and the inference and evaluation pipeline are released.
- **[2026-11]** Paper released on [arXiv](https://arxiv.org/abs/2611.00041).

## Overview

MedChain-R1 localizes a target across a sequence of medical images: a change between scans, or the same structure across slices, views or modalities. Given the images and a clinical question, the model first writes an image-grounded rationale in `<think>…</think>` and then returns one bounding box `<answer>(x1,y1),(x2,y2)</answer>` in pixel coordinates.

The models are Qwen3.5 fine-tuned on **MedChain**, 182,573 box-conditioned rationales over 8 tasks and 10 imaging modalities, followed by GRPO with an IoU reward.

## Release Plan

- [x] Paper on arXiv
- [x] MedChain-R1-4B, MedChain-R1-9B and MedChain-R1-27B checkpoints
- [x] MedChain annotations (CoT-SFT and GRPO splits)
- [x] Inference and MedSG-Bench evaluation
- [ ] Training pipeline (rationale generation, dCoT-SFT, GRPO)

## Model Zoo

| Model | Base | MedSG-Bench mIoU / Acc@0.5 | Weights |
| :-- | :-- | :-: | :-- |
| MedChain-R1-27B | Qwen3.5-27B | 77.24 / 85.20<sup>†</sup> | [🤗 adidukrembzuai/MedChain-R1-27B](https://huggingface.co/adidukrembzuai/MedChain-R1-27B) |
| MedChain-R1-9B | Qwen3.5-9B | 77.54 / 84.87 | [🤗 adidukrembzuai/MedChain-R1-9B](https://huggingface.co/adidukrembzuai/MedChain-R1-9B) |
| MedChain-R1-4B | Qwen3.5-4B | 75.97 / 83.67 | [🤗 adidukrembzuai/MedChain-R1-4B](https://huggingface.co/adidukrembzuai/MedChain-R1-4B) |

Scores of the released checkpoints on all 9,630 MedSG-Bench test questions, measured with `evaluate.py` (greedy decoding, bf16, batch size 1, 1,200 new tokens). The 9B and 4B checkpoints are CoT-SFT + GRPO models and differ from the checkpoints behind the paper's GRPO rows; the model cards give the training stage of each. <sup>†</sup>The 27B score is the dCoT-SFT result from Table 1 of the paper.

## Installation

```bash
git clone https://github.com/genmilab/MedChain-R1.git
cd MedChain-R1
pip install torch            # a build that matches your GPU
pip install -r requirements.txt
```

Optional: `pip install flash-linear-attention==0.5.2` enables the fast kernels for Qwen3.5's linear-attention layers (used for the reported 9B results). Without it, `transformers` falls back to a slower implementation and prints a notice; outputs can differ very slightly.

## Quick Start

```bash
python inference.py --model adidukrembzuai/MedChain-R1-9B \
    --images scan_1.png scan_2.png \
    --question "Compare these two images carefully and give me the coordinates of their difference."
```

The script prints the rationale, the answer and the parsed box. From Python:

```python
import torch
from medchain_r1 import generate, load_model, parse_box

device = torch.device("cuda:0")
model, processor = load_model("adidukrembzuai/MedChain-R1-9B", device)
response = generate(model, processor,
                    [{"images": ["scan_1.png", "scan_2.png"],
                      "question": "Compare these two images carefully and give me the coordinates of their difference."}],
                    device)[0]
print(response)             # <think> ... </think><answer>(x1,y1),(x2,y2)</answer>
print(parse_box(response))  # [x1, y1, x2, y2]
```

`generate` appends the instruction the models were trained with (*First output the thinking process in `<think> </think>` tags and then output the bounding box in `<answer>(x1,y1),(x2,y2)</answer>` tags.*). Process one example at a time: batched generation produced degenerate outputs for some checkpoints.

## Evaluation on MedSG-Bench

Download the evaluation file from [MedChain-R1-data](https://huggingface.co/datasets/adidukrembzuai/MedChain-R1-data) and the MedSG-Bench test images from the MedSG-Bench release ([Yue et al., arXiv:2505.11852](https://arxiv.org/abs/2505.11852)), then run:

```bash
hf download adidukrembzuai/MedChain-R1-data eval/test.jsonl --repo-type dataset --local-dir .

# single GPU
python evaluate.py --model adidukrembzuai/MedChain-R1-9B --data eval/test.jsonl \
    --image_root /path/to/MedSG-Bench --output_dir results/medchain-r1-9b

# 8 GPUs on one node
torchrun --nproc_per_node=8 evaluate.py --model adidukrembzuai/MedChain-R1-9B --data eval/test.jsonl \
    --image_root /path/to/MedSG-Bench --output_dir results/medchain-r1-9b
```

| Output | Content |
| :-- | :-- |
| `predictions.json` | one row per question: model response, parsed box, ground-truth box, IoU |
| `metrics.json` | per-task and overall mIoU and Acc@0.3 / 0.5 / 0.7 |
| `failures.json` | questions whose generation raised an error (reported, never silently dropped) |

Large evaluations can be split over several jobs with `--shard K/N` and combined with `python merge_predictions.py results/shard_*/predictions.json --output results/merged`.

<details>
<summary><b>Data format</b></summary>

`--data` is a JSONL file with one question per line, in either format:

```json
{"id": "...", "task": "Registered_Diff",
 "messages": [{"role": "user", "content": [{"type": "image", "image": "MedSG-Bench/Task1/a.png"},
                                           {"type": "image", "image": "MedSG-Bench/Task1/b.png"},
                                           {"type": "text", "text": "Compare these two images ..."}]},
              {"role": "assistant", "content": [{"type": "text", "text": "<answer>(82,190),(93,204)</answer>"}]}]}
{"id": "...", "task": "...", "images": ["...", "..."],
 "conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "(x1,y1),(x2,y2)"}]}
```

Image paths are resolved relative to `--image_root`. A malformed line stops the run with its line number.

</details>

## Data

[MedChain-R1-data](https://huggingface.co/datasets/adidukrembzuai/MedChain-R1-data) (CC BY 4.0) contains the evaluation file, the development sets, and the CoT-SFT (152,396 rows, 150,573 IDs) and GRPO (32,000 IDs) annotation files with the MedChain rationales. Images are not included; they come from the MedSG-Bench release.

## Results

MedSG-Bench (Table 1 of the paper). Each cell is mIoU / Acc@0.5 (%) on all 9,630 test questions; the best value in each column is in bold.
RDG / NRDG: registered / non-registered difference grounding; MV: multi-view; OT: object tracking; VCG: concept; VPG: patch; CMG: cross-modal; RG: referring grounding.

| Model | Size | RDG | NRDG | MV | OT | VCG | VPG | CMG | RG | Avg. |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Qwen2.5-VL | 72B | 4.37 / 2.60 | 3.46 / 0.80 | 7.22 / 2.78 | 13.11 / 7.70 | 10.33 / 3.50 | 26.45 / 6.30 | 16.32 / 7.00 | 20.19 / 14.10 | 13.35 / 6.12 |
| InternVL3 | 78B | 0.20 / 0.00 | 0.53 / 0.00 | 6.35 / 2.43 | 13.03 / 8.00 | 3.57 / 0.90 | 11.81 / 2.50 | 3.34 / 0.85 | 12.76 / 8.10 | 6.44 / 2.90 |
| LLaVA-OneVision | 72B | 2.58 / 0.80 | 2.87 / 0.90 | 11.74 / 1.39 | 9.61 / 2.30 | 10.95 / 3.30 | 32.38 / 20.30 | 16.24 / 5.40 | 15.43 / 6.68 | 13.21 / 5.18 |
| Migician | 7B | 15.26 / 7.80 | 14.49 / 6.10 | 18.16 / 7.84 | 21.38 / 14.90 | 14.23 / 7.20 | 28.87 / 13.70 | 21.41 / 12.15 | 25.30 / 18.02 | 20.29 / 11.39 |
| Qwen3.5 (zero-shot) | 27B | 0.00 / 0.00 | 0.00 / 0.00 | 8.48 / 4.88 | 28.39 / 24.50 | 0.25 / 0.00 | 2.50 / 0.20 | 0.25 / 0.00 | 0.82 / 0.00 | 4.42 / 3.15 |
| HuatuoGPT-Vision | 34B | 1.44 / 0.00 | 2.15 / 0.00 | 9.41 / 1.65 | 13.25 / 8.30 | 6.43 / 0.70 | 14.53 / 1.40 | 10.60 / 2.60 | 8.60 / 1.75 | 8.57 / 2.09 |
| MedGemma | 27B | 0.01 / 0.00 | 0.06 / 0.00 | 5.29 / 2.26 | 22.26 / 16.10 | 2.27 / 0.00 | 3.11 / 0.30 | 2.92 / 0.35 | 5.35 / 0.61 | 4.94 / 2.14 |
| MedGRPO-7B-RL | 7B | 0.09 / 0.00 | 0.06 / 0.00 | 3.68 / 1.48 | 17.63 / 15.00 | 4.57 / 0.40 | 18.44 / 1.20 | 0.78 / 0.15 | 9.31 / 3.37 | 6.27 / 2.45 |
| MedSeq-Grounder | 7B | 83.29 / 93.20 | **83.72** / **94.10** | 55.03 / 60.19 | 62.10 / 67.20 | 74.11 / 82.60 | 85.25 / 98.80 | 78.77 / 82.75 | 60.43 / 65.59 | 72.55 / 79.71 |
| MedChain-R1 (dCoT-SFT) | 4B | 82.86 / 93.30 | 81.30 / 91.20 | 54.01 / 58.97 | 64.77 / 71.00 | 70.64 / 78.80 | 90.21 / 99.70 | 83.39 / 87.00 | 69.67 / 79.28 | 74.96 / 82.37 |
| MedChain-R1 (+GRPO) | 4B | 83.82 / **94.50** | 83.21 / 92.70 | 54.80 / 59.93 | 67.90 / 76.20 | 66.09 / 72.10 | 89.43 / 99.80 | 83.59 / 87.55 | 70.72 / 80.30 | 75.32 / 82.89 |
| MedChain-R1 (dCoT-SFT) | 9B | 84.00 / 93.10 | 83.02 / 91.60 | 55.87 / 60.98 | 67.46 / 75.00 | 74.64 / 83.20 | 91.22 / **99.90** | 84.16 / 87.40 | 70.77 / 78.95 | 76.60 / 83.55 |
| MedChain-R1 (+GRPO) | 9B | **84.16** / 93.20 | 83.12 / 91.40 | 56.98 / 62.02 | 67.65 / 74.90 | **74.80** / 82.80 | 91.22 / 99.80 | **84.82** / **88.25** | 70.53 / 79.22 | 76.90 / 83.82 |
| MedChain-R1 (dCoT-SFT) | 27B | 81.87 / 93.00 | 80.97 / 91.60 | **60.14** / **66.72** | **69.53** / **78.30** | 74.64 / **83.30** | **91.87** / **99.90** | 84.24 / 88.15 | **72.51** / **81.98** | **77.24** / **85.20** |

## Repository Structure

```
MedChain-R1/
├── inference.py            # run a model on your own image sequence
├── evaluate.py             # benchmark evaluation (single GPU or torchrun)
├── merge_predictions.py    # combine sharded evaluations and recompute metrics
├── medchain_r1/
│   ├── boxes.py            # box parsing, IoU and metric aggregation used for all reported numbers
│   ├── data.py             # loading of MedSG-Bench style JSONL files
│   └── model.py            # model loading, prompt construction and generation
├── assets/
└── docs/                   # project page
```

## Limitations

Research code and models, not validated for diagnosis or clinical use. The training rationales were written with the annotated box in view, so the generated reasoning explains a predicted region and should not be read as a faithful record of the model's internal computation. Evaluation is limited to MedSG-Bench.

## Citation

If you find this work useful, please cite:

```bibtex
@article{dukre2026think,
  title   = {Think Before You Locate: Clinical Chain-of-Thought Supervision for Sequential Medical Image Grounding},
  author  = {Dukre, Adinath Madhavrao and Kolli, Govinda and Lu, Yifan and Zou, Ziyun and Wasi, Azmine Toushik and
             Atito, Sara and Bozorgtabar, Behzad and Mahapatra, Dwarikanath and Awais, Muhammad and Razzak, Imran},
  journal = {arXiv preprint arXiv:2611.00041},
  year    = {2026}
}
```

## Acknowledgements

The IoU and metric code in `medchain_r1/boxes.py` is adapted from the MedSG-Bench evaluation code (Apache-2.0); the benchmark and training annotations come from MedSG-Bench / MedSG-188K (CC BY 4.0). The models are built on [Qwen3.5](https://github.com/QwenLM).

## License

This project is released under the [Apache License 2.0](LICENSE). MedSG-Bench images and annotations keep their original licences and are not distributed here.
