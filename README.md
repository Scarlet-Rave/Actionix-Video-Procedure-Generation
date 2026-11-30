# Actionix

**Actionix turns instructional video into an editable procedure draft in English and Bahasa Melayu.** The review workspace connects candidate steps to timestamped footage so a person can check the evidence, correct the wording, and export the saved procedure.

**Final Year Project**  
*Deep Learning System for Human-Object Interaction Recognition in Instructional Videos for Automated Procedure Generation*  
Repository name `Actionix-Video-Procedure-Generation` · GitHub `Scarlet-Rave`

## Project overview

Actionix combines video classification, evidence-linked drafting, and a review interface. This curated source-code portfolio includes the React and FastAPI application, the Core recognition implementation, and selected screenshots, documentation, and exports. Full video recognition requires separately obtained artifacts. A live demonstration website is unavailable.

### Problem and objectives

Instructional videos contain useful task knowledge, but converting them into written steps requires tracking actions, objects, and timing. Similar motions can describe different operations, and occlusion or incomplete coverage can make a tool or target ambiguous. Actionix explores how software can surface candidate steps while giving reviewers access to the source evidence.

- Recognize candidate verbs, nouns, and fine-grained actions in short video windows.
- Combine overlapping evidence into an ordered timeline and draft bilingual instructions from it.
- Give reviewers a way to edit, reorder, save, and export procedures while preserving evidence and uncertainty.
- Evaluate the classifier heads and fusion on a documented validation split and record the limits of the end-to-end evaluation.

### Main features

| Feature | What the implementation supports |
| --- | --- |
| Video upload and processing | Upload instructional video and follow Core recognition and draft-generation progress when the required runtime is configured. |
| Bilingual review | Inspect English and Malay wording, play timestamped evidence, edit or reorder steps, and review uncertain tool or target information. |
| Procedure library | Search saved procedures, filter by review or document availability, and reopen records for editing and export. |
| AI assistant | Ask questions about a draft preview, a saved procedure, or the procedure library using bounded retrieval. |
| Document export | Generate Word and PDF from saved procedure wording and produce a separate Word export using a supplied company template. |

## Application screenshots

![Actionix upload screen showing the file picker and bilingual generation controls](docs/assets/screenshots/upload.jpg)

*The upload workspace presents the input controls and the flow from video selection through bilingual generation, review, and export.*

![Actionix procedure library showing search filters and saved procedure entries](docs/assets/screenshots/library.jpg)

*The procedure library shows saved development examples, review status, search filters, and document availability.*

## System architecture

![Actionix architecture diagram showing the Core recognition workflow and separate durable job workflow](docs/assets/diagrams/architecture.svg)

*Actionix FYP architecture figure. The upper track is the Core path described below. The lower track represents the separate legacy job worker.*

React handles the browser workflow. FastAPI coordinates uploads, recognition, drafts, review, and exports. MySQL stores video and procedure records, job and review state, and artifact references. Uploaded media and generated files use local storage. The Core recognition worker reads configured model artifacts and returns structured results to the API. The separate job worker supports earlier perception pipelines and can be left disabled for this publication copy.

### End-to-end processing workflow

```text
Upload video → decode and sample windows → frozen VideoMAE → verb, noun, action heads
             → rank action candidates with fixed fusion → consolidate temporal events
             → draft English and Malay wording → preview and save → human review
             → searchable procedure library and Word/PDF export
```

| Stage | Input and output |
| --- | --- |
| Input | An uploaded instructional video. The backend assigns a video record ID and retains the source media for evidence playback. |
| Recognition output | Ranked action candidates, related verb and noun labels, timestamps, and window references. |
| Draft output | Ordered English and Malay procedure steps linked to video evidence, with uncertainty and tool or target details where available. |
| Saved output | A procedure record that can be reviewed, corrected, searched, and exported to DOCX or PDF. |

## Core human-object interaction recognition

### VideoMAE feature extraction

The Core scan uses two-second windows with a default one-second stride. PyAV decodes the source, and the runtime samples 16 frames for each window. A single pass through the frozen VideoMAE-S encoder yields a temporal and spatial grid of hidden tokens. Three independent pooling operations derive a global clip vector, a time-preserving sequence, and a time-by-region representation. The encoder weights stay fixed during classifier training.

### Verb, noun, and action classifiers

| Trained head | Encoder representation | Prediction |
| --- | --- | --- |
| Verb V2 | Global pooled vector `[384]` | Operation or motion across 24 verb classes |
| Noun V4 | Spatiotemporal features `[8, 2, 2, 384]` | Object category across 74 training-seen noun classes |
| Action V3 | Temporally ordered features `[8, 384]` | Fine-grained action across 320 eligible action classes |

The verb head is a vector classifier. The selected noun and action heads preserve spatial-temporal and temporal information respectively. The output vocabularies and checkpoint identities are pinned by the runtime.

### Prediction fusion

For each eligible action `a`, the fixed scoring rule adds the log-probabilities from the action head and the matching verb and noun labels. Each term has weight one. The small constant keeps the logarithm defined for a zero probability.

```text
score(a) = log(P_action(a) + ε)
         + log(P_verb(verb(a)) + ε)
         + log(P_noun(noun(a)) + ε)

ε = 1e-12
```

The rule ranks candidates using the class mapping. Its scores provide a ranking for review without a calibration claim.

### Temporal event consolidation

Adjacent windows can merge when their top action matches, or when they agree on the verb and one window's top action appears in the other's top five. A fixed rank vote chooses the event candidate. Single-window events are retained, and every window belongs to one candidate event. Events retain their window indices and time intervals for playback and review. This rule-based consolidation can preserve overlap when the source windows overlap.

## Drafting, review, and export

### Bilingual procedure generation

The Core draft service sends structured event text to a pinned Qwen3-VL build through local Ollama. Qwen assists with English and Malay wording from the existing evidence. Video perception stays in Core recognition. The service validates the returned wording and keeps source action identities and timestamps tied to their evidence. A deterministic bilingual fallback covers supported wording cases. Unsupported or invalid output can stop generation.

### Human review, persistence, and the procedure library

Reviewers can inspect source clips at the step level, edit instructions and metadata, reorder steps, and mark a procedure reviewed. Saving a generated draft uses a backend receipt to persist the corresponding procedure in MySQL. Subsequent corrections are stored with the procedure and can be reopened through the library. Edits can return a reviewed procedure to draft so it can be checked again.

### AI assistant

The assistant uses local Ollama with `deepseek-r1:14b` as the default model. It looks up bounded context for a single saved procedure, across the procedure library, or in a draft preview. The answer can reference procedure steps and their evidence. Questions unsupported by the available records can receive an explicit unavailable-information response. The assistant reads procedure context and has no procedure-editing role.

### Document generation and sample outputs

The export workflow produces standard **DOCX** and **PDF** documents from the saved procedure. A separate DOCX flow can apply a supplied company template. Template files from the research environment are excluded from this release.

[Download the sample Word procedure](docs/assets/examples/sample-procedure.docx) · [Download the matching sample PDF](docs/assets/examples/sample-procedure.pdf)

Both files are existing Actionix exports from the same archived development review. They preserve the English and Malay instructions, evidence intervals, the screwdriver's **candidate** status pending verification against the source footage, and the **confidence not recorded** qualification. They illustrate document output from the review workflow. The research results below describe the scope of validation.

## Research methodology and model performance

### Methodology

The Core studies used a selected camera view from Assembly101 and separated training and validation by physical recording. The documented subset contains 8,417 training rows across 30 recordings and 3,493 validation rows across 11 recordings. The frozen encoder supplied features to multiple head variants. Validation macro-F1 informed checkpoint and head selection, and the same validation split was used to assess fusion.

### Assembly101 validation results

| Model | Validation examples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Verb V2 | 3493 | 39.54% | 0.255279 |
| Noun V4 | 3419 | 21.53% | 0.060498 |
| Action V3 | 2642 | 16.65% | 0.031590 |
| Fused Action Prediction | 2642 | 18.66% | 0.032623 |

- **Different denominators.** All 3,493 rows were eligible for verbs. The noun head evaluated 3,419 rows with labels seen in training and excluded 74 out-of-vocabulary rows. The action evaluation covered the 320 classes with at least five training examples. Action V3 and fusion used the same 2,642 eligible rows, **75.64%** of the validation set.
- **What the metrics measure.** Accuracy is the fraction of eligible rows whose top prediction is correct. Macro-F1 averages class-level F1 across the fixed vocabulary, giving each class equal weight. The recorded calculation includes zero-support classes as zero.
- **Effect of fusion.** Fusion increased correct top predictions from 440 to 493 on the same 2,642 rows. That is about **2.01 percentage points** in accuracy and **0.001033** in macro-F1. The gain was uneven across classes, and macro precision decreased. These results come from the validation split used for model selection.

### Independent evaluation and limitations

The saved formal five-video protocol remained pending. A separate exploratory Core case used one recording and an AI-assisted reference. All three automatic attempts failed. A later offline recovery preserved **159 candidate steps from 222 recognition windows** and recovered wording from saved evidence. Only **two of 24** reference rows mapped to the eligible fine-action IDs. The exact-ID comparison with temporal intersection-over-union of at least 0.50 reported **F1 = 0**.

The exploratory reference lacked independent human verification. Reliable automatic procedure generation, independently rated bilingual quality, and authoring-time savings remain unestablished. The documented research figures come from the FYP's *Final Evaluation Evidence Report* and *Independent Core Evaluation Report*.

## Software and technologies

| Area | Technologies | Use in Actionix |
| --- | --- | --- |
| Programming and databases | <picture><img alt="Python" src="https://img.shields.io/badge/Python-334155?style=flat-square"></picture> <picture><img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-334155?style=flat-square"></picture> <picture><img alt="MySQL" src="https://img.shields.io/badge/MySQL-334155?style=flat-square"></picture> | Python services and research code, JavaScript/JSX UI, and relational persistence. |
| AI and deep learning | <picture><img alt="VideoMAE" src="https://img.shields.io/badge/VideoMAE-334155?style=flat-square"></picture> <picture><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-334155?style=flat-square"></picture> <picture><img alt="Transformers" src="https://img.shields.io/badge/Transformers-334155?style=flat-square"></picture> | Frozen video encoder and trained classifier heads. Optional local Ollama serves the Qwen formatter and DeepSeek-R1 assistant. |
| Computer vision and video | <picture><img alt="PyAV" src="https://img.shields.io/badge/PyAV-334155?style=flat-square"></picture> | Core video decoding and frame sampling. The separate legacy worker uses OpenCV, Grounding DINO, and MediaPipe. |
| Frontend | <picture><img alt="React" src="https://img.shields.io/badge/React-334155?style=flat-square"></picture> <picture><img alt="React Router" src="https://img.shields.io/badge/React%20Router-334155?style=flat-square"></picture> <picture><img alt="Vite" src="https://img.shields.io/badge/Vite-334155?style=flat-square"></picture> | Browser workspace for upload, review, the procedure library, and assistant. |
| Backend and APIs | <picture><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-334155?style=flat-square"></picture> <picture><img alt="SQLAlchemy" src="https://img.shields.io/badge/SQLAlchemy-334155?style=flat-square"></picture> <picture><img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-334155?style=flat-square"></picture> | Uvicorn serves the API. SQLAlchemy and PyMySQL connect to MySQL. |
| Document generation | <picture><img alt="python-docx" src="https://img.shields.io/badge/python--docx-334155?style=flat-square"></picture> <picture><img alt="ReportLab" src="https://img.shields.io/badge/ReportLab-334155?style=flat-square"></picture> <picture><img alt="pypdf" src="https://img.shields.io/badge/pypdf-334155?style=flat-square"></picture> | Word and PDF generation and document handling. |
| Development tools | <picture><img alt="pnpm" src="https://img.shields.io/badge/pnpm-334155?style=flat-square"></picture> <picture><img alt="Vitest" src="https://img.shields.io/badge/Vitest-334155?style=flat-square"></picture> | Locked frontend dependencies and selected component and API tests. Backend tests use Python's unittest. |

The primary recognition stack is VideoMAE, PyTorch, Transformers, and PyAV with the selected trained heads. The optional Gemini integration belongs to the separate legacy worker path. Experimental evaluations and their environments sit outside this release.

## Repository structure

```text
Actionix-Video-Procedure-Generation/
├── README.md
├── backend/                    FastAPI app, API routes, services and selected tests
├── database/schema.sql         MySQL schema without seed data
├── frontend/                   React app, pnpm lockfile and UI attributions
├── procedural_models_core_v3/  VideoMAE, classifier heads and fusion source
└── docs/
    ├── PUBLICATION.md          Setup and asset provenance
    ├── RECOGNITION_ARTIFACTS.md External recognition requirements
    ├── FILE_ALLOWLIST.txt      Prepared source and asset inventory
    └── assets/
        ├── diagrams/
        ├── examples/
        └── screenshots/
```

## Installation and configuration

**Fresh installation and end-to-end execution of this publication copy have not been verified.** Use the following as local configuration guidance for inspecting the app and preparing an isolated checkout.

1. Use Python 3.11, Node.js 24, pnpm 11, and a local MySQL instance as the documented starting environment. Create a fresh Python virtual environment and install `backend/requirements.txt`.
2. Create an empty MySQL database and a dedicated account. Create `backend/.env` from `backend/.env.example` locally and supply your own credentials. In `backend/`, run `python -m app.init_db` to create missing tables. The checked-in `database/schema.sql` is a schema reference.
3. Keep `ACTIONIX_PIPELINE_WORKER_ENABLED=false` and leave `CORE_BEST_HEAD_API_ENABLED` unset for source-only setup. From `backend/`, use `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
4. From `frontend/`, use `pnpm install --frozen-lockfile` and `pnpm dev`. The documented local frontend is `http://localhost:5173`. Use `frontend/.env.example` for API endpoint overrides. Keep secrets out of browser-visible `VITE_` settings.
5. Configure Ollama only for features that need it. The assistant uses its own local model. Core bilingual formatting uses the pinned Qwen build. The optional legacy Gemini mode uses a backend process environment variable.

See the [publication setup and asset notes](docs/PUBLICATION.md) for the exact retained configuration and local setup scope.

### External model artifacts

This source-code release excludes Assembly101 recordings and raw annotations, VideoMAE weights, trained classifier checkpoints, the Assembly101-derived class map, other required recognition artifacts, research feature caches, private database records, confidential templates, and the original research environment.

Full Core video recognition requires platform-compatible PyTorch and the pinned VideoMAE configuration and weights, the three trained heads, class map and taxonomy, the best-head manifest and inference lock, and selected metadata identities. The runtime checks manifest, model, and checkpoint identities. The included clip and scan manifests retain their integrity checks. Obtain cleared artifacts separately and follow the [external artifact inventory](docs/RECOGNITION_ARTIFACTS.md) before attempting to enable recognition.

## Technical skills demonstrated

- Video feature extraction and temporal modeling with frozen pretrained encoders.
- Classifier training, vocabulary and split management, fixed-score fusion, and interpretation of class-imbalanced metrics.
- Full-stack API and database integration, including evidence-linked review and editable bilingual outputs.
- Reproducibility controls through pinned model identities, data splits, run metadata, and source-only packaging.
- Document automation, asynchronous workflow feedback, and local model integration.

## Current limitations and future improvements

| Current limitation | Future improvement |
| --- | --- |
| The action vocabulary covers only eligible training classes, and rare or visually similar actions remain difficult. | Extend coverage and evaluate per-class errors on an independent recording split. |
| Adjacent window rules supply approximate event boundaries and can preserve overlaps. | Evaluate event timing and boundary accuracy with independently reviewed temporal annotations. |
| Automatic bilingual generation can fail on unsupported wording, and tool identity may remain uncertain. | Measure human-rated wording quality, correction effort, and system failure rates on a held-out cohort. |
| This source-only checkout lacks the cleared artifact bundle and has not been installed and run from scratch. | Verify a fresh local setup and prepare an authorized, portable recognition artifact bundle. |

## Technical documentation

- [Publication setup, scope, and asset provenance](docs/PUBLICATION.md)
- [External recognition artifacts and retained checks](docs/RECOGNITION_ARTIFACTS.md)
- [Prepared source and asset inventory](docs/FILE_ALLOWLIST.txt)
- [UI attributions](frontend/ATTRIBUTIONS.md)

## Attribution and licensing

The screenshots are Actionix FYP application captures, the architecture diagram is the original FYP dissertation Figure 3, and the sample documents are paired exports from an archived development review. Credit the Actionix FYP project when referencing the examples and retain the [UI attribution notice](frontend/ATTRIBUTIONS.md) for the interface assets.

Assembly101 and the exact pretrained VideoMAE checkpoint used by the project declare **CC BY-NC 4.0**. Review the applicable terms before redistributing recordings, annotations, weights, derived class mappings, or trained heads. The Core used VideoMAE for its frozen encoder. [Assembly101 project and license](https://assembly-101.github.io/) · [VideoMAE research implementation](https://github.com/MCG-NJU/VideoMAE) · [Pretrained checkpoint model card](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2)

Project-wide redistribution clearance remains open. The approved examples do not establish rights over the complete project. Actionix has no project-wide open-source license assigned.

## Disclaimer

Actionix is an academic research prototype. Predictions and generated instructions can be incomplete, inaccurate, or unsupported by the source video. Verify actions, tools, targets, timing, and wording against the source before operational use. Human review remains necessary for any procedure used beyond demonstration.
