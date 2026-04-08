# SketchHopper

**Sketch-based parametric CAD generation with a vision-language model.**

![SketchHopper architecture](assets/architecture.png)

SketchHopper is a research prototype that translates 3D geometric input
(point clouds derived from free-hand sketches) into editable
[CadQuery](https://github.com/CadQuery/cadquery) Python code, so designers
can fine-tune generated models with the full expressiveness of a parametric
CAD workflow rather than being stuck with a static mesh.

The project explores a question that came out of recent work on LLMs for
design and manufacturing: code is a much richer output modality for CAD
than meshes or Gaussian splats, because it preserves *intent* and exposes
*editable parameters*. The challenge is grounding a code-generation language
model in real 3D geometry.

---

## Approach

The encoder is trained from scratch and emits a fixed-length sequence of
soft tokens that live in the language model's hidden space. These tokens
are concatenated to the front of the text token embeddings, so the LLM can
attend over geometry and instruction jointly. The original design used
3D-LLaVA's Omni Superpoint Transformer as the encoder, but its scene-scan
inductive biases turned out to be a poor fit for whole-object inspection,
so the encoder was replaced with a TR-Net-inspired architecture: per-point
MLPs followed by global self-attention, then adaptive pooling to a fixed
token budget.

![TR-Net encoder architecture](assets/encoder_trnet.png)

CadQuery was chosen over Grasshopper / `.ghx` as the target representation
because it's Python-based (the LLM already has a strong syntactic prior),
human-readable, and dramatically more token-efficient than the GUI-laden
XML format.

---

## Results

The model was trained on **184 (point cloud, code) pairs** — 46 base models
from the CadQuery example library and the
[`cqterrain`](https://github.com/medicationforall/cqterrain) /
[`cqfantasy`](https://github.com/medicationforall/cqfantasy) repositories,
expanded 4× through parameter-variation augmentation. Training ran on a
single Apple M4 Mac mini using the MPS backend.

| Metric                | Value   |
|-----------------------|---------|
| Best validation loss  | 0.0626  |
| Best epoch            | 11 / 15 |
| Trainable parameters  | LoRA (r=16, α=32) + encoder |
| Base model            | CodeLlama-7B-Instruct |

![Training and validation loss](assets/training_curve.png)

Both training and validation loss dropped from ~0.85 to under 0.1 within
the first five epochs, with overfitting onset visible after epoch 11 — the
expected pattern for a small dataset.

### What worked

The model learned CadQuery syntax cleanly: correct method chaining
(`.workplane().circle().extrude()`), appropriate use of `loft()`, `union()`,
`cut()`, parameterized variable names, and well-formed Python structure.
LoRA fine-tuning successfully adapted the language model to the CadQuery
domain.

### What didn't (and what it taught me)

The most interesting result was a failure case I now call **semantic
hallucination**. Given a point cloud of a *gear*, the model generated
syntactically valid code for a *chess rook*. After manually fixing a few
undefined variables, the code executed and produced a coherent rook mesh —
just not the right object.

**Input:**

![Input ground truth: gear](assets/input_gear.png)

**Output (after debugging undefined variables):**

![Model output: hallucinated rook](assets/output_rook.png)

Three things were going on:

1. **Dataset bias.** The chess rook appeared multiple times in the
   training set across augmentations, creating a strong prior.
2. **Geometric ambiguity.** Gears and rooks both have rotational symmetry
   and a cylindrical base, so the encoder's pooled representation was
   probably too coarse to distinguish them.
3. **Zero-shot autoregressive generation.** Without chain-of-thought or
   post-generation validation, the model fell back to memorized patterns
   instead of reasoning about the input.

The post-debug rook is actually evidence that the geometric channel is
*partially* working — the model knows the output should be rotationally
symmetric and vertically stacked. The failure is in identity, not in
spatial reasoning, which points clearly at the next set of improvements.

---

## Setup

```bash
git clone https://github.com/<your-username>/sketchhopper.git
cd sketchhopper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CadQuery and Open3D have native dependencies — see their respective docs
if installation fails on your platform.

---

## Usage

The pipeline has four data steps and then training / inference.

### 1. Build the dataset

```bash
# Extract CadQuery code cells from a notebook
python src/data/extract.py path/to/CQ_examples.ipynb \
    --output-dir dataset/raw_code

# Execute each script, export STL, sample point clouds, render sketch views
python src/data/generate.py \
    --input-dir dataset/raw_code \
    --output-dir dataset/processed

# Augment via parameter variation (4× recommended)
python src/data/augment.py \
    --processed-dir dataset/processed \
    --output-dir dataset/augmented \
    --variations 4

# Build the final manifest expected by the trainer
python src/data/build_dataset.py \
    --processed-dir dataset/processed \
    --augmented-dir dataset/augmented \
    --output train_dataset.json
```

### 2. Train

```bash
python src/train.py \
    --data-file train_dataset.json \
    --output-dir checkpoints \
    --device mps \
    --epochs 15
```

Use `--device cuda` or `--device cpu` if you're not on Apple Silicon. The
script saves a checkpoint every epoch and tracks the best one as
`sketchhopper_best.pt`, plus a `history.json` of train / val losses.

### 3. Inference

```bash
python src/inference.py \
    --checkpoint checkpoints/sketchhopper_best.pt \
    --point-cloud path/to/your_pointcloud.npy
```

If `--point-cloud` is omitted, a random sample from `train_dataset.json`
is used and the ground-truth code is printed for comparison.

---

## Project structure

```
sketchhopper/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/               figures used in this README
└── src/
    ├── model.py          PointCloudEncoder + SketchHopperModel
    ├── train.py          Training loop with LoRA + differential LRs
    ├── inference.py      Streaming code generation
    └── data/
        ├── extract.py        notebook → individual .py files
        ├── generate.py       .py → STL → point cloud → sketch views
        ├── augment.py        parameter variation
        └── build_dataset.py  → train_dataset.json
```

---

## Limitations and what I'd try next

This was a course project with a small dataset and a single-machine
training budget, and it shows. The directions that look most promising:

- **Stronger sketch ↔ 3D bridge.** SketchSampler + PointNet is a legacy
  CNN-era approach. A CLIP-based method like ClipXPlore would give a more
  VLM-native shape embedding, with the bonus of textual CLIP supervision
  during training.
- **Bigger model + few-shot CoT.** Zero-shot generation from a 7B model
  is the wrong tool for code that needs to declare its own variables
  consistently. A larger backbone with chain-of-thought planning, plus
  post-generation validation (the way Cursor handles it), should fix the
  variable-hallucination class of bugs entirely.
- **Documentation injection.** Tools like Context7 can stream up-to-date
  CadQuery API docs into the context at inference time, which should
  reduce hallucinated function calls.
- **More data, more diverse.** 184 examples is not enough to learn a
  useful sketch-to-CAD distribution. The dataset bias toward repeated
  rooks is the smoking gun here.

---

## References

1. Makatura, Foshey, et al. *How can large language models help humans in
   design and manufacturing?* (2023)
2. Li, Pan, Bousseau, Mitra. *Sketch2CAD: Sequential CAD modeling by
   sketching in context.* ACM TOG, 2020.
3. Gao, Yu, Sheng, Song, Xu. *SketchSampler: Sketch-based 3D
   reconstruction via view-dependent depth sampling.* CVPR, 2022.
4. Deng, He, Jiang, Wang, et al. *3D-LLaVA: Towards generalist 3D LMMs
   with omni superpoint transformer.* CVPR, 2025.
5. Li, Wang, Zhang, Wu. *TR-Net: A transformer-based neural network for
   point cloud processing.* ISPRS Annals, 2022.
6. CadQuery community. [CadQuery](https://github.com/CadQuery/cadquery), 2020.
7. medicationforall.
   [`cqterrain`](https://github.com/medicationforall/cqterrain) and
   [`cqfantasy`](https://github.com/medicationforall/cqfantasy).
