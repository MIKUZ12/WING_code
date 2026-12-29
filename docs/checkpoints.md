# Checkpoints and model assets

## Download weights

[Jam1e3/WING_model](https://huggingface.co/Jam1e3/WING_model/tree/main) hosts
the weights. The [checkpoint table](../README.md#checkpoints) links to each
file or folder. Run the commands below from the repository root and download
only the assets you need.

### Training weights

Save the planner and RGB student at the paths used in the
[training guide](training.md). The RGB student extracts latent targets. The
Stage-I planner initializes Stage-II training.

```bash
mkdir -p checkpoints outputs
base=https://huggingface.co/Jam1e3/WING_model/resolve/main
curl -fL -C - "$base/wing_pretrain/step_060000.pt" \
  -o checkpoints/wing_stage1.pt
curl -fL -C - "$base/wing_lam/student179h_invariance_w1_seed20260722.pt" \
  -o outputs/wing_lam_rgb_student.pt
```

The WING-LAM teacher and the source LAM checkpoint (`LAM_400k.ckpt`) are
separate from the RGB student. Neither is included in this release.

### LIBERO and RoboCasa–GR1

For [LIBERO](libero.md), download the policy and its dataset statistics
together. Set these paths before running the evaluation commands.

```bash
mkdir -p checkpoints/libero
base=https://huggingface.co/Jam1e3/WING_model/resolve/main/wing-libero
export LIBERO_CHECKPOINT="$PWD/checkpoints/libero/step_040000.pt"
export LIBERO_DATASET_STATS="$PWD/checkpoints/libero/dataset_stats.json"
curl -fL -C - "$base/step_040000.pt" -o "$LIBERO_CHECKPOINT"
curl -fL -C - "$base/dataset_stats.json" -o "$LIBERO_DATASET_STATS"
```

For [RoboCasa–GR1](robocasa.md), use this value of `ROBOCASA_EVAL_CKPT`
in place of the example training-run path.

```bash
mkdir -p checkpoints/robocasa
export ROBOCASA_EVAL_CKPT="$PWD/checkpoints/robocasa/step_200000.pt"
curl -fL -C - https://huggingface.co/Jam1e3/WING_model/resolve/main/wing-robocasa/step_200000.pt \
  -o "$ROBOCASA_EVAL_CKPT"
```

### RoboTwin 2.0

Choose [step_080000](https://huggingface.co/Jam1e3/WING_model/tree/main/wing-robotwin/step_080000_parts)
or [color_jitter_strong](https://huggingface.co/Jam1e3/WING_model/tree/main/wing-robotwin/color_jitter_strong_parts).
Each folder contains three consecutive parts of one checkpoint. The following
Bash command streams them into a single file in order, using about 12.10 GB
of disk space. Set `variant` to select the other checkpoint.

```bash
variant=step_080000  # or color_jitter_strong
(
  set -e
  mkdir -p checkpoints/robotwin
  cd checkpoints/robotwin
  base="https://huggingface.co/Jam1e3/WING_model/resolve/main/wing-robotwin/${variant}_parts"
  curl -fL "$base/SHA256SUMS" -o "$variant.sha256"
  if [[ ! -f "$variant.pt" ]]; then
    for part in 000 001 002; do
      curl -fL "$base/$variant.part-$part.pt"
    done > "$variant.pt.partial"
    mv "$variant.pt.partial" "$variant.pt"
  fi
  sha256sum -c "$variant.sha256"
)
```

Once the checksum reports `OK`, point [RoboTwin evaluation](robotwin.md)
to the assembled file.

```bash
export ROBOTWIN_CHECKPOINT="$PWD/checkpoints/robotwin/$variant.pt"
```

If you already have the three parts, run the following commands inside their
folder. Replace `step_080000` with `color_jitter_strong` for the other variant.

```bash
cat step_080000.part-{000,001,002}.pt > step_080000.pt
sha256sum -c SHA256SUMS
```

## Policy bundle contents

For evaluation, pair each policy with its resolved training configuration,
dataset normalization and spectral statistics. The Hub includes
`dataset_stats.json` for LIBERO only. Supply the remaining files separately.
The release does not include a real-robot policy checkpoint.

For example, a local LIBERO directory might contain these files.

```text
checkpoints/libero/
  step_040000.pt
  config.yaml
  dataset_stats.json
  spectral_stats.pt
```

`config.yaml` must record the trained architecture, camera order/resolution,
action/state dimensions, sampling stride, and spectral settings. The
`configuration.json` files on the Hub do not contain the resolved training
configuration.

The external video backbone is
[Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B).
Follow [installation](installation.md) to configure its download cache or a local
model directory. AllTracker and EgoHOS assets are needed for the teacher
data-preparation workflow described in [WING-LAM](lam.md).

Training and inference load tensor state dictionaries. Module renaming does not
rename learned tensor keys. Saved Hydra targets must reference the installed
`wing` modules. Teacher-target metadata uses `wing_lam_checkpoint`, and student
initialization metadata uses `init_wing_lam_checkpoint`; re-export assets that
use earlier field names before distributing them. Whole-object Python pickle
checkpoints and optimizer-state resumes across different environments are not a
supported migration format.

## Training assets

Stage-II training requires:

1. Stage-I planner weights and a dimension-matched ActionDiT initialization.
2. Dataset normalization JSON, text embeddings, and the selected VAE cache.
3. WING-LAM target caches and their matching Full-K4 normalization statistics.

The [training guide](training.md) shows how to create ActionDiT initialization
from the Stage-I checkpoint. Action dimensions are 7 for LIBERO, 14 for
RoboTwin, and 44 for the supplied RoboCasa recipe. Stage-I human-video training
data and recipes are not bundled, so a Stage-I checkpoint is required to use
the documented Stage-II flow.

## Inference assets

A trained policy still needs its matching normalization files and Wan VAE.
Text conditioning requires either the configured text encoder/tokenizer or
cached embeddings for the exact formatted instruction. Stage-I initialization
weights and offline training target caches are not required by the deployment
client when a complete final policy checkpoint is loaded. See
[artifact relocation](real_robot.md#relocate-inference-artifacts) before moving
a bundle to another machine.

Keep public configs, cache manifests, indices, and checkpoint metadata free of
credentials and private machine paths. Dataset indices can include resolved
video paths; URL encoding a path does not anonymize it. Publish portable paths
or regenerate indices for the distributed data layout.
