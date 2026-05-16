# SeeGreen Model Ledger

Models themselves are gitignored (`models/*.pt`, `models/*.onnx`, etc. — see `.gitignore`). This file is the record of what each `.pt` file is, where it came from, and how it performs. Update it after every training run.

| File | Phase | Source run | Date | mAP50 | mAP50-95 | Notes |
|---|---|---|---|---|---|---|
| seegreen_detector_v1.pt | 1 | runs/detect/seegreen_v1 | YYYY-MM-DD | 0.?? | 0.?? | first usable detector (placeholder) |

## Conventions

- Filename pattern: `seegreen_<role>_v<N>.pt` where role is `detector` (Stage 1) or `classifier` (Stage 2).
- Bump the version on any retrain that changes data, hyperparameters, or architecture.
- Keep the previous version's `.pt` around locally until the new one is verified on a real-walk webcam test.

## How to back up models

Local models are not in git, but you should still have a backup. Options in increasing effort:

1. Manual copy to OneDrive / Google Drive.
2. Push to a Hugging Face Hub model repo (free, version-aware).
3. Roboflow's "Deploy" tab in the workspace — uploads weights and gives you a hosted inference endpoint.
