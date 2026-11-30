# Full recognition artifact dependencies

**Full recognition is unavailable in this source-only release.** The verb, noun and action classifier code, VideoMAE feature extraction, fusion, scan and event code are present. The checked-in clip and scan manifests are unchanged. They depend on the omitted best-head manifest and the files listed below. The original best-head manifest contains private absolute cache paths. The inference lock, run results and cache metadata are tied to the original research layout.

The guards still check the original manifest digests, code and artifact hashes, model identities and selected checkpoints. Git attributes preserve the checked-in line endings for files covered by the guards. Keep the API flag unset for the source-only setup. Simply supplying a VideoMAE download will not satisfy the current runtime.

For a future full release, obtain authorization for each asset, verify its provenance, and define a portable artifact layout. Reconcile the manifests and checksum constants with the actual authorized files and verify the guards and the full workflow. The pretrained model is [MCG-NJU/videomae-small-finetuned-ssv2](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2). The model card identifies the terms for the upstream checkpoint. The three trained heads are distinct local artifacts.

## Omitted dependencies in the existing pins

These are publication-root-relative locations taken from the original runtime manifests. The cache entries below are metadata identities, separate from the excluded bulk tensors.

| Expected path | Role |
| --- | --- |
| `backend/CORE_BEST_HEAD_RUNTIME_V1.json` | clip/scan dependency |
| `procedural_models_core_v3/BEST_HEAD_INFERENCE_V1_LOCK.json` | inference lock |
| `procedural_models_core_v3/FROZEN_HEADS_CLASS_MAP.json` | Assembly101-derived class map. Obtain the exact pinned file from an authorized source for full recognition. Redistribution clearance is pending. |
| `procedural_models_core_v3/checkpoints/videomae-small-finetuned-ssv2/config.json` | clip/scan dependency |
| `procedural_models_core_v3/checkpoints/videomae-small-finetuned-ssv2/preprocessor_config.json` | clip/scan dependency |
| `procedural_models_core_v3/checkpoints/videomae-small-finetuned-ssv2/pytorch_model.bin` | clip/scan dependency |
| `procedural_models_core_v3/classifier_runs_v2/train/20261027T173018Z_cc468b04/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v2/train/20261027T173018Z_cc468b04/verb/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v2/train/20261027T173018Z_cc468b04/verb/best.pt` | checkpoint |
| `procedural_models_core_v3/classifier_runs_v2/train/20261027T173018Z_cc468b04/verb/history.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v3_temporal/train/20261028T063438Z_24d64e8f/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v3_temporal/train/20261028T063438Z_24d64e8f/action/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v3_temporal/train/20261028T063438Z_24d64e8f/action/best.pt` | checkpoint |
| `procedural_models_core_v3/classifier_runs_v3_temporal/train/20261028T063438Z_24d64e8f/action/history.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v4_spatiotemporal/train/20261029T104146Z_8269f3b0/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v4_spatiotemporal/train/20261029T104146Z_8269f3b0/noun/RESULT.json` | selection proof |
| `procedural_models_core_v3/classifier_runs_v4_spatiotemporal/train/20261029T104146Z_8269f3b0/noun/best.pt` | checkpoint |
| `procedural_models_core_v3/classifier_runs_v4_spatiotemporal/train/20261029T104146Z_8269f3b0/noun/history.json` | selection proof |
| `procedural_models_core_v3/data/fine-grained-annotations/actions.csv` | taxonomy |
| `procedural_models_core_v3/feature_caches/videomae_full/FULL_PLAN.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_spatiotemporal_full/MANIFEST.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_spatiotemporal_full/MANIFEST.sha256.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_spatiotemporal_full/PLAN.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_temporal_full/TEMPORAL_FULL_MANIFEST.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_temporal_full/TEMPORAL_FULL_MANIFEST.sha256.json` | cache identity |
| `procedural_models_core_v3/feature_caches/videomae_temporal_full/TEMPORAL_FULL_PLAN.json` | cache identity |
