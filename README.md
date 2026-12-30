# Actionix

**Actionix converts instructional videos into written procedures in English and Bahasa Melayu.**

Upload a video of a person performing a task. Actionix analyses the hand actions, prepares a draft procedure, and links each step to the matching part of the video. You can then review the draft, correct any mistakes, and export it as a Word or PDF file.

I developed this project as my Final Year Project.

## Screenshots

![The Actionix upload page](docs/assets/screenshots/upload.jpg)

![The Actionix procedure library](docs/assets/screenshots/library.jpg)

## Main features

- Creates draft procedures in two languages from a video
- Plays the video clip related to each step
- Allows users to edit, reorder, save and search procedures
- Answers questions about a procedure through a built-in assistant
- Exports procedures to Word or PDF ([see a sample PDF](docs/assets/examples/sample-procedure.pdf))

## How it works

1. The system divides the video into 2-second segments.
2. An AI model predicts the action and the object in each segment.
3. Related segments are combined into steps, which are written in both languages.
4. A person reviews the steps before the procedure is used.

## Important notes

- **This is a research prototype.** In testing, it identified the exact action correctly about 19% of the time, from 320 possible actions. Always review the generated steps.
- **The trained AI models are not included in this repository**, so video recognition does not work immediately after download. The source code is available, and the rest of the application can be set up.
- Installation, the library, and Word and PDF export were tested with sample data in December 2026. Video recognition was not tested, because it needs the trained models.

## Project structure

| Section | File Location |
| --- | --- |
| Pages and buttons | `frontend/src/pages/` and `frontend/src/components/` |
| Colours and layout | `frontend/src/styles/` |
| Server and its features | `backend/app/routers/` and `backend/app/services/` |
| Database tables | `backend/app/models/` (`database/schema.sql` is a reference copy) |
| AI recognition code | `procedural_models_core_v3/` |

Please do not move or edit `procedural_models_core_v3/` or the `CORE_*.json` files. The application checks their exact location and contents.

## Getting started

**Requirements:** Python 3.11, Node.js 24, pnpm 11 and MySQL.

1. Create an empty MySQL database.
2. Copy `backend/.env.example` to `backend/.env` and enter your database login details.
3. Start the server:

   ```bash
   cd backend
   pip install -r requirements.txt
   python -m app.init_db
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

4. Open a second terminal and start the website:

   ```bash
   cd frontend
   pnpm install --frozen-lockfile
   pnpm dev
   ```

5. Open http://localhost:5173 in your browser.

## Further documentation

- [Full details: AI method, test results and limitations](docs/DETAILS.md)
- [Setup notes and image credits](docs/PUBLICATION.md)
- [AI model files that are not included](docs/RECOGNITION_ARTIFACTS.md)

**Built with:** Python, FastAPI, React, MySQL, PyTorch and VideoMAE.

**Credits and usage:** The training data (Assembly101) and the VideoMAE model are for non-commercial use only (CC BY-NC 4.0). This project does not have an open-source license yet. See also the [UI credits](frontend/ATTRIBUTIONS.md).
