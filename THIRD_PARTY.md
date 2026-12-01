# Third-party code, weights and data

No third-party source code is copied into this repository. SmolVLA is the official implementation of
**LeRobot 0.7.0** (Apache-2.0), installed with pip and used unchanged; `code/train_lerobot_fp32.py` only wraps
`lerobot-train` to keep an fp32 copy of the bf16 trainable tensors.

| Component | Source | Licence |
| --- | --- | --- |
| SmolVLA implementation, training and evaluation scripts | huggingface/lerobot 0.7.0 | Apache-2.0 (`licenses/lerobot_LICENSE.txt`) |
| SmolVLA (method) | Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*, 2025 | - |
| Initial weights | `lerobot/smolvla_base`; SmolVLM2 backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | Apache-2.0 (`licenses/MODEL_LICENSES.md`) |
| PushT simulator | huggingface/gym-pusht | Apache-2.0 (`licenses/gym-pusht_LICENSE.txt`) |

**Data.** `lerobot/pusht` (MIT) is downloaded by LeRobot at run time and not redistributed; SoC-Reach is generated
locally by `code/socreach.py`. **Weights.** The released checkpoints are fine-tunes of `lerobot/smolvla_base` (Apache-2.0).
