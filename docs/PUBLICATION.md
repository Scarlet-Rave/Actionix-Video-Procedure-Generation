# Actionix source publication notes

Actionix assembles editable English and Malay procedures from task video. This source-only copy includes the React/Vite interface, FastAPI APIs, and MySQL schema. It preserves the VideoMAE recognition, classifier heads, prediction fusion, event consolidation, and bilingual draft generation. The review, library, assistant, Word and PDF export, and company-template workflows are also included. Selected tests use synthetic data or mocks. See [the file allowlist](FILE_ALLOWLIST.txt) for the exact inventory.

## Configure a fresh local checkout

1. Use Python 3.11, Node.js 24 and pnpm 11 as starting points from the project environment. In a fresh virtual environment, install `backend/requirements.txt`. The Python dependencies and frontend lockfile were installed and tested on Windows in December 2026.
2. Create an empty local MySQL database and dedicated user. Copy `backend/.env.example` to `backend/.env` locally and fill in that account's credentials. The entry point `python -m app.init_db`, run from `backend/`, creates missing tables in the configured database. `database/schema.sql` is the checked-in reference schema and contains no seed records.
3. From `backend/`, start `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Keep the job worker disabled with `ACTIONIX_PIPELINE_WORKER_ENABLED=false` for this copy. Leave `CORE_BEST_HEAD_API_ENABLED` unset in the backend process environment. The API is designed for local use. Its upload and mutation endpoints need access controls before any public deployment.
4. From `frontend/`, copy `.env.example` to `.env` if you need to override the local defaults. Install with `pnpm install --frozen-lockfile`, then start `pnpm dev`. The frontend uses the live API and Vite defaults to port 5173. Keep secrets out of `VITE_` settings.

The source-only copy has no pinned recognition model bundle and no seeded library. [Recognition artifact dependencies](RECOGNITION_ARTIFACTS.md) lists the missing files and explains the preserved checks. The optional recognition requirements list covers Python libraries and assumes a separately installed, platform-compatible PyTorch build. The earlier job pipeline also requires OpenCV, Grounding DINO and its checkpoint, a MediaPipe hand-landmarker model, and whichever AI backend the selected mode uses. Those assets are out of scope for this copy.

The assistant calls local Ollama at `http://127.0.0.1:11434` and defaults to `deepseek-r1:14b`, configurable with `ASSISTANT_MODEL`. Bilingual formatting uses a pinned Ollama build of `qwen3-vl:8b-instruct-q4_K_M` and has deterministic wording for supported cases. The optional legacy `hybrid_gemini` pipeline reads `GEMINI_API_KEY` from the backend process environment. Cloud processing should use only material cleared for that service. None of these AI services is needed to inspect the source.

## Demonstration and release review

The existing `python -m app.import_procedure --video-id <id> --json <file>` command imports validated procedure JSON for an existing video record. Source inspection indicates a way to demonstrate the library, editing and export without recognition. In a future clean demo, upload a rights-cleared clip through `POST /api/videos` using a disposable local database with the worker disabled, import clearly labelled synthetic procedure JSON, and verify the review and export flow. Use an original blank DOCX if demonstrating the template flow.

### Included portfolio assets

| Asset | Provenance and credit |
| --- | --- |
| [Upload screenshot](assets/screenshots/upload.jpg) | Actionix FYP capture `actual-upload.jpg`. It shows the empty upload interface. Retain the [UI attribution notice](../frontend/ATTRIBUTIONS.md). |
| [Library screenshot](assets/screenshots/library.jpg) | Actionix FYP capture `actual-library.jpg`. It shows generic development procedure titles and statuses. Retain the UI attribution notice. |
| [Architecture diagram](assets/diagrams/architecture.svg) | Original Actionix FYP dissertation Figure 3. It illustrates the Core recognition and durable job workflows. Credit the Actionix FYP project. |
| [Sample Word procedure](assets/examples/sample-procedure.docx) and [sample PDF procedure](assets/examples/sample-procedure.pdf) | Existing Actionix exports `saved-procedure.docx` and `saved-procedure.pdf` from the same archived development review. Credit the Actionix FYP project. Both retain bilingual wording, candidate-tool qualifications and the recorded confidence status. |

These files are approved Actionix project examples copied from the originals. The sample exports illustrate the saved review workflow and carry no source video. The V3 film remains excluded because the Assembly101 excerpt requires a separate redistribution decision for this portfolio. The review screenshot remains excluded pending clearance for its embedded source video frame.

Confirm publication rights for the project source, branding and UI before public release. Assembly101 and the upstream VideoMAE weight declare CC BY-NC 4.0. Raw Assembly101 media and annotations are excluded. The Assembly101-derived classifier class map is an external recognition dependency. Its redistribution clearance is pending. Confirm the terms for the class map and trained heads before distributing them. Review individual model terms before hosting weights. [Assembly101 publisher](https://assembly-101.github.io/) · [VideoMAE model card](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2)

The existing [UI attribution notice](../frontend/ATTRIBUTIONS.md) is included. The Grounding DINO vendor tree and local modifications are excluded. If needed for a later release, use the upstream license and document any reintroduced modifications. [Grounding DINO upstream](https://github.com/IDEA-Research/GroundingDINO)
