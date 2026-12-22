# WM_Latent_LeWorldModel

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `prediction.world_dynamics` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | simulated physics / synthetic video generated in code/wm.py (seed 777) |
| Verdict | **pass** - converged, better than the reference |
| Metric | 5-step latent error / no-change error = **0.5606** (reference: chance / trivial baseline = 1.0) |
| Training loss, first 10 % → last 10 % | 0.38159 → 0.15385 |
| Compute | 0.003 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

LeWorldModel-style JEPA latent world model: point mass renders, action-conditioned predictor, VC regulariser (Workshop stand-in for SIGReg); latent variance 1.0278 (collapse check > 1e-3); 800 train / 100 test sequences; 5000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wm.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wm.py --model leworldmodel
python - <<'EOF'
import json; print(json.load(open("runs/wm_leworldmodel/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
