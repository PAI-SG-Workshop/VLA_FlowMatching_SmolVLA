# VLA_FlowMatching_SmolVLA

**SmolVLA (450M VLA) on PushT and SoC-Reach - tensor test, bf16 defect, convergence and plateau (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). Policy repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Method

LeRobot 0.7.0 `SmolVLAPolicy`: SmolVLM2-500M backbone (first 16 layers, frozen) + flow-matching action expert, chunk 50, official training preset, batch 8, bf16 autocast. *base* = initialised from `lerobot/smolvla_base` (robot-pretrained), PushT's camera renamed to `camera1`; *vlm* = SmolVLM2 weights only, action expert random. *socreach10k / 50k / 200k* = SoC-Reach with 10,000 / 50,000 / 200,000 generated episodes, *socreach500* = 500 (the 2,000-episode set and every smaller set are prefixes of the larger ones); *aug* = LeRobot's official image augmentation (`--dataset.image_transforms.enable=true`). *fp32* = trained with an fp32 master copy of the bf16 trainable tensors (`code/train_lerobot_fp32.py`); runs without it are the official behaviour, where 33 expert RMSNorm weights never update (tensor test T5). *c10* = `chunk_size=10`. *n8* = executed with `n_action_steps=8` (inference setting only). Budgets in the run name (30k / 40k / 60k / 80k; 80k runs decay the learning rate over 80k steps); otherwise PushT bf16 10k, PushT fp32 30k, SoC-Reach 20k.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**PushT** (`lerobot/pusht`, MIT): 206 episodes / 25,650 frames, 96 x 96 image + 2-D state, 2-D target-position action, one instruction; last 10 % of episodes held out for the offline loss (`--dataset.eval_split=0.1`). Closed loop: `lerobot-eval` in `gym-pusht` on every saved checkpoint, env seeds from 100000 (disjoint from training), 50 episodes on the curve and 200 episodes at the published checkpoints; success = target coverage >= 95 %, *max coverage* = mean of the per-episode maximum coverage.

**SoC-Reach** (generated, `code/socreach.py`): Level-1 synthetic scene with six unique (shape, colour) primitives, an agent ring and an instruction naming one object (*move to the red T-shape*); 2,000 expert episodes / 24,947 frames (seeds 777000+). Closed loop on 200 unseen scenes (seeds 990000+): *success* = reach the instructed object; with the instruction swapped to another object of the same scene, *follow* = reach the newly named object and *habit* = reach the original target. A policy that ignores language cannot follow above chance; the expert oracle gives success = follow = 1.000 (evaluation gate).

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results

### PushT (mean of seeds; range in brackets)

| Run | Budget (steps) | Seeds | Final success, % (range) | Episodes | Final max coverage | Best success on the 50-episode curve, % (step) | Held-out loss: min (step) -> final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pusht_smolvla_base` | 10000 | 2 | 0.0% (0.0) | 50 | 0.318 (0.041) | 0.0 (2000) | 0.391 (7500) -> 0.399 |
| `pusht_smolvla_base` (n8) | 10000 | 2 | 0.0% (0.0) | 50 | 0.303 (0.045) | 1.0 (3000) | 0.391 (7500) -> 0.399 |
| `pusht_smolvla_vlm` | 10000 | 2 | 0.0% (0.0) | 50 | 0.242 (0.013) | 0.0 (2000) | 0.401 (7500) -> 0.410 |
| `pusht_smolvla_vlm` (n8) | 10000 | 2 | 0.0% (0.0) | 50 | 0.193 (0.015) | 0.0 (1000) | 0.401 (7500) -> 0.410 |
| `pusht_smolvla_base_fp32` | 30000 | 2 | 3.0% (6.0) | 50 | 0.573 (0.032) | 4.0 (21000) | 0.429 (4000) -> 0.687 |
| `pusht_smolvla_base_fp32_aug` | 30000 | 2 | 4.0% (0.0) | 50 | 0.545 (0.036) | 4.0 (27000) | 0.399 (10000) -> 0.473 |
| `pusht_smolvla_vlm_fp32` | 30000 | 2 | 1.0% (2.0) | 50 | 0.444 (0.066) | 1.0 (18000) | 0.435 (7000) -> 0.667 |
| `pusht_smolvla_base_fp32_60k` | 60000 | 2 | 3.0% (2.0) | 50 | 0.539 (0.063) | 5.0 (36000) | 0.443 (4000) -> 0.981 |

**Findings.**

- **Robot pretraining helps**: at 30k steps PushT max coverage is 0.57 from `smolvla_base` vs 0.44 from SmolVLM2 weights only (2 seeds each).
- **PushT plateaus**: doubling the budget to 60k gives coverage 0.54 and 3.0 % success, far below Diffusion Policy.
- **Language grounding on SoC-Reach**: with a swapped instruction SmolVLA follows the newly named object 0.21 of the time (20k, n8) vs 0.09 at most for the language-free policies (ACT, Diffusion).
- **Neither budget nor chunk length lifts the plateau**: 40k steps gives success 0.23 / follow 0.24; `chunk_size=10` gives 0.22 / 0.21 (20k: 0.26 / 0.21).
- **Over-fitting on 2,000 episodes**: in the 40k runs the training loss falls to 0.025 while the held-out loss rises from 0.48 to 1.16.
- **Data was the bottleneck - more generated episodes lift the plateau** (40k steps, n8; success / follow / final held-out loss): 2,000 episodes 0.23 / 0.24 / 1.16 (2 seeds); 10,000 episodes 0.59 / 0.54 / 0.25 (2 seeds); 50,000 episodes 0.65 / 0.65 / 0.17 (3 seeds). With 10,000+ episodes the held-out loss keeps falling instead of rising.
- **Image augmentation helps only when data is scarce** (20k steps, follow): 2,000 episodes 0.21 -> 0.29 with augmentation; 10,000 episodes 0.39 -> 0.36.
- **80k steps (n8; success / follow)**: 2,000 episodes 0.25 / 0.21 (2 seeds); 50,000 episodes 0.88 / 0.88 (2 seeds); 200,000 episodes 0.94 / 0.94 (1 seeds). A longer budget does not rescue 2,000 episodes (held-out loss rises to 1.47); success saturates between 50,000 and 200,000 episodes.
- **Robot pretraining speeds up convergence but does not change the end point** (50,000 episodes, 80k steps, n8): `smolvla_base` 0.88 / 0.88 (2 seeds) vs SmolVLM2 weights only 0.91 / 0.91 (2 seeds); with a 40k budget the VLM-only init reached only 0.52 / 0.53.
- **More data does not help a language-free policy**: ACT on 10,000 episodes follows 0.10.

### SoC-Reach language grounding (200 scenes, last checkpoint)

| Run | Execution | Seeds | Success, own instruction (range) | Follow, swapped instruction (range) | Habit, swapped (range) | Best follow (step) |
| --- | --- | --- | --- | --- | --- | --- |
| `socreach10k_smolvla_base_fp32` | n_action_steps=8 | 2 | 0.400 (0.080) | 0.390 (0.030) | 0.107 (0.005) | 0.397 (18000) |
| `socreach10k_smolvla_base_fp32_40k` | n_action_steps=8 | 2 | 0.587 (0.025) | 0.542 (0.025) | 0.083 (0.005) | 0.562 (36000) |
| `socreach10k_smolvla_base_fp32_aug` | n_action_steps=8 | 2 | 0.335 (0.010) | 0.358 (0.075) | 0.100 (0.010) | 0.390 (19000) |
| `socreach200k_smolvla_base_fp32_80k` | n_action_steps=8 | 1 | 0.945 | 0.935 | 0.040 | 0.940 (64000) |
| `socreach50k_smolvla_base_fp32_40k` | n_action_steps=8 | 3 | 0.653 (0.020) | 0.645 (0.025) | 0.097 (0.040) | 0.645 (40000) |
| `socreach50k_smolvla_base_fp32_80k` | n_action_steps=8 | 2 | 0.883 (0.075) | 0.883 (0.105) | 0.045 (0.010) | 0.895 (76000) |
| `socreach50k_smolvla_vlm_fp32_40k` | n_action_steps=8 | 2 | 0.522 (0.145) | 0.530 (0.110) | 0.113 (0.035) | 0.530 (40000) |
| `socreach50k_smolvla_vlm_fp32_80k` | n_action_steps=8 | 2 | 0.905 (0.040) | 0.913 (0.045) | 0.050 (0.010) | 0.923 (72000) |
| `socreach_smolvla_base_fp32` | checkpoint value | 2 | 0.165 (0.050) | 0.147 (0.005) | 0.138 (0.005) | 0.175 (10000) |
| `socreach_smolvla_base_fp32` | n_action_steps=8 | 2 | 0.258 (0.025) | 0.215 (0.000) | 0.188 (0.035) | 0.253 (14000) |
| `socreach_smolvla_base_fp32_40k` | checkpoint value | 2 | 0.185 (0.030) | 0.162 (0.025) | 0.125 (0.020) | 0.172 (38000) |
| `socreach_smolvla_base_fp32_40k` | n_action_steps=8 | 2 | 0.230 (0.010) | 0.242 (0.025) | 0.165 (0.040) | 0.242 (34000) |
| `socreach_smolvla_base_fp32_80k` | n_action_steps=8 | 2 | 0.247 (0.015) | 0.215 (0.000) | 0.145 (0.030) | 0.255 (32000) |
| `socreach_smolvla_base_fp32_aug` | n_action_steps=8 | 2 | 0.305 (0.050) | 0.285 (0.020) | 0.167 (0.045) | 0.310 (17000) |
| `socreach_smolvla_base_fp32_c10` | checkpoint value | 2 | 0.220 (0.020) | 0.205 (0.010) | 0.128 (0.005) | 0.253 (13000) |

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `smolvla_base_pusht_v3` | **FAIL** | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | INFO | PASS | - | PASS | PASS | 2.213 | - | 33 lost updates (torch.bfloat16, torch.float32); official LeRobot SmolVLA from lerobot/smolvla_base (finding 1) |
| `smolvla_vlm_pusht_v3` | **FAIL** | PASS | PASS | INFO | PASS | PASS | FAIL | PASS | INFO | PASS | - | PASS | PASS | 1.984 | - | 33 lost updates (torch.bfloat16, torch.float32); official LeRobot SmolVLA, VLM-only init (finding 1) |
| `smolvla_vlm_pusht_fp32n` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 2.748 | - | same test with an fp32 master copy of 129 bf16 trainable params |

## Weights

Release **v1.0** (7 files, SHA-256 in `SHA256SUMS.txt`): `pusht_smolvla_base_fp32_60k_s777.tar` (60000 steps), `pusht_smolvla_base_fp32_60k_s778.tar` (60000 steps), `socreach50k_smolvla_base_fp32_40k_s777.tar` (40000 steps), `socreach50k_smolvla_base_fp32_40k_s778.tar` (40000 steps), `socreach50k_smolvla_base_fp32_40k_s779.tar` (40000 steps), `socreach50k_smolvla_base_fp32_80k_s777.tar` (80000 steps), `socreach50k_smolvla_vlm_fp32_80k_s777.tar` (80000 steps) - the LeRobot `pretrained_model` folder of the last checkpoint, including the normaliser statistics. SmolVLA checkpoints declare the inputs actually trained on (2-D state, `camera1`; `code/fix_smolvla_ckpt.py`) - rename the dataset / environment camera to `observation.images.camera1`.

```python
import tarfile; tarfile.open('pusht_smolvla_base_fp32_60k_s777.tar').extractall('.')
from lerobot.policies.factory import get_policy_class
policy = get_policy_class('smolvla').from_pretrained('pusht_smolvla_base_fp32_60k_s777')
```

**Licence.** Code, documentation and the released weights of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). LeRobot (used unchanged, not included) is Apache-2.0; PushT data MIT. See THIRD_PARTY.md.

## Run

```bash
bash code/setup_env.sh
R='{"observation.image":"observation.images.camera1"}'
python code/tensor_test_lerobot.py --name smolvla_base --path lerobot/smolvla_base --repo lerobot/pusht --bf16 --rename "$R"   # T5 fails: bf16 lost update
python code/tensor_test_lerobot.py --name smolvla_fp32 --path lerobot/smolvla_base --repo lerobot/pusht --bf16 --rename "$R" --fp32_trainable
LEROBOT_TRAIN="python code/train_lerobot_fp32.py" bash code/run_lerobot.sh pusht_smolvla_base_fp32_60k_s777 --policy.path=lerobot/smolvla_base --rename_map="$R" --policy.scheduler_decay_steps=60000 --dataset.repo_id=lerobot/pusht --dataset.eval_split=0.1 --steps=60000 --batch_size=8 --seed=777 --env_eval_freq=0 --accelerator.mixed_precision=bf16
python code/fix_smolvla_ckpt.py --run pusht_smolvla_base_fp32_60k_s777
python code/eval_ckpts.py --run pusht_smolvla_base_fp32_60k_s777 --rename "$R"
```
Exact arguments of every run: `results/runs/<run>/train_config.json`.
