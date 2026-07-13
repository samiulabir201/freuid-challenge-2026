# Model weights

The frozen weights are **hosted on Hugging Face** (too large for git):

**https://huggingface.co/abir221/freuid-2026-sota-dinov3-lora**

- Architecture: DINOv3 ViT-L/16 (`vit_large_patch16_dinov3.lvd1689m`), LoRA
  (r=32, α=64) **merged** into the trunk, multi-token head. Config:
  `configs/sota_dinov3_lora.yaml`.
- Inference rank-averages `ep1.pt, ep2.pt, ep3.pt` with hflip TTA. Each checkpoint
  holds the full merged `state_dict` → load with `pretrained=False`, no network at
  runtime (`HF_HUB_OFFLINE=1`).
- sha256 for every checkpoint is pinned in `manifest.json` (matches the HF files
  and `sota_results.json`).

## For the offline Docker image

Download the three ensemble checkpoints into this folder before `docker build`:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil, pathlib
repo = "abir221/freuid-2026-sota-dinov3-lora"
for f in ["ep1.pt", "ep2.pt", "ep3.pt"]:
    p = hf_hub_download(repo, f)
    shutil.copy(p, pathlib.Path("models") / f)
PY
```

`docker/entrypoint.sh` auto-selects the last three `ep*.pt` for the rank-averaged
ensemble.

## License

The weights are derivatives of Meta **DINOv3** and are governed by the
**DINOv3 License** (not Apache-2.0). The project *code* is Apache-2.0.
