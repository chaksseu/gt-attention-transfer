# GT Attention Transfer

**Can we change the subject while keeping its surroundings?** This two-branch
experiment generates an edit from noise with Stable Diffusion 3.5 Medium.
A ground-truth (GT) mask selects which image patches can exchange source
features. The default transfers Q, K and V only between non-edit patches (NN).

[Method](#method) · [Setup](#setup) · [Run an edit](#edit-an-image) · [Controls](#controls)

## Qualitative results

![Four PIE-Bench comparisons with source, mask, generation and NN QKV edit](assets/examples.jpg)

White marks the edit region. **Generation** uses the target prompt alone.
**NN · QKV** uses the same prompt and initial noise with source transfer.
All examples use seed 42, 33 Euler steps, CFG 4.5 and 24 joint-attention blocks.

The cake changes shape while the cup and wood grain remain visible. The parrot
lands on the original leaf, and the jumping dog stays close to the source
scale. **Failure case:** the bicycle gains rust but its frame geometry and
viewpoint change. Preserving the surroundings leaves the object inside the
mask free to change.

<details>
<summary>PIE-Bench sample IDs and exact prompts</summary>

| ID | Source prompt | Target prompt |
| --- | --- | --- |
| `423000000002` | a round shape cake with orange frosting on a wooden plate | a star shape cake with orange frosting on a wooden plate |
| `121000000008` | a butterfly on a leaf in the garden | a parrot on a leaf in the garden |
| `521000000001` | a greyhound running through the grass | a greyhound jumping through the grass |
| `000000000000` | a slanted mountain bicycle on the road in front of a building | a slanted rusty mountain bicycle on the road in front of a building |

</details>

### Which features matter?

![Cake and parrot edits with Q, K, V and QKV transferred separately on NN](assets/components.jpg)

Only the transferred components change across columns. In these examples,
Q alone recovers some layout, K alone produces nearly flat backgrounds, and
V alone brings back much of the original color and texture. Compare the
veins of the leaf and the size of the parrot between V and QKV. These are
individual examples, not a benchmark ranking.

### Logit transfer on NN

![Cake with no transfer, 50% and 100% source logits, and full logit plus value transfer](assets/logits.jpg)

The cup reappears with partial logit transfer. With full source logits the
background is still pale. Adding source V restores the dark tabletop and
the bark around the board in this example. The four outputs use the same
seed, prompt and GT mask. [Run these conditions](#run-logit-transfer).

## Method

### 1. Two branches share one noise sample

Let $z_s$ be the encoded source image and $\epsilon$ the initial noise.
At each noise level $\sigma_i$, the source branch reads a noisy version of
the original image with its source prompt. The editing branch starts at
the same noise and follows the target prompt.

$$
\epsilon \sim \mathcal{N}(0,I), \qquad
x_i^{s}=(1-\sigma_i)z_s+\sigma_i\epsilon, \qquad
x_0^{e}=\epsilon .
$$

Here $i$ counts solver steps from $\sigma_0=1$ to $\sigma_T=0$.
We recompute the source features at each step. Only the editing branch
advances by integrating a velocity.

### 2. Choose the connections

**N** denotes non-edit patches and **E** editable patches. For image-to-image
attention (II), the default applies the following rule at every primary block.

| Query row ↓ / Key and value columns → | N | E |
| --- | --- | --- |
| **N** | **NN · source Q, K, V** | NE · current edit |
| **E** | EN · current edit | EE · current edit |

This is a per-connection operation. For example, an N query uses source Q
when reading N keys, and its current Q when reading E keys. Text connections,
secondary self-attention and the unconditional pass receive no direct transfer.

### 3. Preserve the edit's attention mass

For a single head and query row $r$, compute the current edit weights over
**all image and text keys**. Let $J$ be the selected image columns.
Their total weight $m_{r,J}$ is the amount this row already attends to them.

$$
p_r=\operatorname{softmax}\left(\frac{q_r^e (K^e)^\top}{\sqrt{d}}\right),
\qquad m_{r,J}=\sum_{j\in J}p_{rj}.
$$

Use source features for the requested components and current edit features
for the others. For example, QV uses $(q_r^s,K_J^e,V_J^s)$.
Recompute the distribution within $J$ and restore its original total weight.

$$
w_{r,J}=m_{r,J}\operatorname{softmax}\left(
\frac{q'_r(K'_J)^\top}{\sqrt{d}}\right),
\qquad \sum_{j\in J}w_{rj}=m_{r,J}.
$$

Replace only the contribution of those columns to the output.

$$
o'_r=p_r V^e - p_{r,J} V_J^e + w_{r,J} V'_J .
$$

If NN had 30% of this row's attention, it still has 30% after transfer.
Which non-edit patches receive that weight and which values they supply
can change. With V alone the weights stay exactly the same. For multiple
disjoint regions, sum the corrections using the original weights.

### 4. Mix logits before softmax

For `logit` and `logit-v`, compute two scaled dot products on the selected
region, one from the current edit and one from the source. The source
fraction $\alpha$ controls the logits. The independent fraction $\beta$
controls the values.

$$
L^b_{r,J}=\frac{q_r^b (K_J^b)^\top}{\sqrt{d}},\qquad b\in\{e,s\}.
$$

$$
w_{r,J}=m_{r,J}\operatorname{softmax}\left((1-\alpha)L^e_{r,J}+\alpha L^s_{r,J}\right)
$$

$$
V'_J=(1-\beta)V_J^e+\beta V_J^s.
$$

Use the output correction from step 3. With `logit`, $\beta=0$.
With `logit-v`, both fractions default to 1. At full strength, `logit`
matches `qk` and `logit-v` matches `qkv` on the same connections.
At 50%, mixing the two logits differs from interpolating Q and K separately
or averaging the two attention probabilities.

### 5. Update the edit

Let $v_u$ be the unconditional prediction and $v_c'$ the conditional
prediction after transfer. With guidance scale $g$, take one Euler step.

$$
x_{i+1}^{e}=x_i^e+(\sigma_{i+1}-\sigma_i)
\left[v_u+g(v_c'-v_u)\right].
$$

Decode the final edit latent. There is no pixel compositing step, so the
mask does not guarantee exact preservation of the background.

## Setup

Use Python 3.11 and a CUDA GPU with bfloat16 support. Install the CUDA build of
PyTorch 2.9.1 for your system, then install the remaining dependencies in the
same environment. The versions below were tested with CUDA 12.8.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B -m unittest -v
```

The tests run on CPU without a checkpoint. Inference uses the full pipeline
on one GPU. Obtain access to
[Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
and authenticate locally if needed. For offline use, add
`--model path/to/local-diffusers-checkpoint --offline`. Use a complete Diffusers
directory with all three text encoders and safetensors weights.

## Edit an image

Use a 512 × 512 RGB image and a matching grayscale mask in the same orientation.
White marks the area to edit. Black marks the area to preserve. Each 16 × 16
patch is editable when at least half of its pixels are white (intensity ≥ 128).

```bash
python edit.py --image data/source.png --mask data/mask.png \
  --source-prompt "a round cake on a wooden plate" \
  --target-prompt "a star-shaped cake on a wooden plate" \
  --components qkv --regions NN --output outputs/edit.png
```

Each run writes one PNG to a new path. The runner does not save input images,
prompt logs or intermediate tensors.

### PIE-Bench

Prepare PIE-Bench separately. Point `--pie-root` at the directory containing
`mapping_file.json` and `annotation_images/`. The adapter decodes the run-length
mask, marks the one-pixel outer border as editable and removes square brackets
from the prompts. Keep leading zeros in sample IDs.

```bash
python edit.py --pie-root data/PIE-Bench_v1 --sample-id 423000000002 \
  --output outputs/cake-nn.png

python edit.py --pie-root data/PIE-Bench_v1 --sample-id 423000000002 \
  --components none --output outputs/cake-generation.png
```

The second command uses the same target prompt and noise without source
transfer. The default seed is 42. Use a fixed seed when comparing conditions.

### Run logit transfer

The generation command above supplies the first column. These three commands
produce the remaining columns of the logit figure.

```bash
python edit.py --pie-root data/PIE-Bench_v1 --sample-id 423000000002 \
  --components logit --logit-strength 0.5 --output outputs/cake-l50.png

python edit.py --pie-root data/PIE-Bench_v1 --sample-id 423000000002 \
  --components logit --output outputs/cake-l100.png

python edit.py --pie-root data/PIE-Bench_v1 --sample-id 423000000002 \
  --components logit-v --output outputs/cake-l100-v100.png
```

To mix both by half, use `--components logit-v --logit-strength 0.5 --value-strength 0.5`.
Omitting `--value-strength` in that example gives 50% source logits and 100% source V.

## Controls

| Option | Default | Meaning |
| --- | --- | --- |
| `--components` | `qkv` | `none`, `none-native`, `q`, `k`, `v`, `qk`, `qv`, `kv`, `qkv`, `logit`, `logit-v` |
| `--logit-strength` | 1 | Source fraction from 0 to 1 for `logit` or `logit-v` |
| `--value-strength` | 1 | Source fraction from 0 to 1 in modes that transfer V |
| `--regions` | `NN` | One or more distinct II regions, or `ALL` alone |
| `--seed` | 42 | CPU noise generator seed |
| `--steps` | 33 | Euler steps over the model's flow schedule |
| `--cfg` | 4.5 | Classifier-free guidance scale |

The first letter identifies query rows. The second identifies key/value columns.

| Query ↓ / Key, Value → | Non-edit (N) | Edit (E) |
| --- | --- | --- |
| Non-edit (N) | NN | NE |
| Edit (E) | EN | EE |

For example, `--components kv --regions EN` lets editing queries read source
keys and values on non-edit patches. By default, components are replaced at full strength
inside the specified connections only.

- `--regions NN NE EN EE` preserves the attention mass of each region separately.
- `--regions ALL` preserves one total mass over all image keys per query.
  This allows redistribution between N and E.
- `--components none` skips the source pass and uses the same explicit FP32
  conditional attention as the transfer modes, matching the 100-image study.
- `--components none-native` reproduces the original release's `none` setting
  with the default Diffusers attention processor. Numerical differences can
  accumulate across steps even with identical initial noise.

The runner decodes a single 512 × 512 image. The first two figures use archived
256 × 256 previews. The logit figure uses downsampled outputs from this runner.
Expect small pixel differences between runs and archived previews.

## Code and scope

- `edit.py` — CLI, source path, target generation and decoding.
- `transfer.py` — joint attention processors and region math.
- `inputs.py` — PIE-Bench and mask handling.
- `test_transfer.py` — CPU reference calculations and a small SD3 transformer test.

This baseline uses a supplied mask and two branches. It does not require
reference generations, automatic segmentation, or a scoring service.
Results can vary across hardware and software versions.

The figures show selected results on [PIE-Bench](https://github.com/cure-lab/PnPInversion).
Model weights, the full dataset and raw run outputs are excluded. Obtain them separately and
follow their respective terms. The Git ignore file uses an explicit allowlist
to help keep prompts, images, credentials and local artifacts private.
Review any new file before adding it to the allowlist.
