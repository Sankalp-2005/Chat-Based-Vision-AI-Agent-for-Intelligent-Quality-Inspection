# Chat-Based Vision AI Agent for Intelligent Quality Inspection

A Streamlit-only vision AI workspace for building and using image classifiers in quality-inspection workflows. The app accepts dataset folders, can generate datasets with an optional Groq integration, trains an EfficientNetB0-based classifier, persists threads and artifacts locally, and runs image inference from uploads or camera captures.

## What Runs

- `apps/streamlit_app.py` is the only user-facing app.
- `main.py` launches the Streamlit app.
- `backend/services/workflow_service.py` is the internal request-processing layer used by Streamlit.
- `backend/packages/` contains local workflow, storage, ML, camera, audio, and prompt helpers.
- `.runtime/threads/<thread_id>/` stores saved chat state, datasets, archives, trained models, metrics, and labels.

## Setup

Use Python 3.12 or 3.13.

```powershell
uv sync --dev
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env` to enable AI chat, generated dataset creation, and audio transcription. If it is missing, the app still opens and upload-based training/inference paths return clear fallback messages.

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

Equivalent direct command:

```powershell
.\.venv\Scripts\streamlit.exe run apps\streamlit_app.py
```

### Using Docker

You can also run the application using Docker:

```bash
docker build -t vision-ai-agent .
docker run -p 8501:8501 --env-file .env vision-ai-agent
```

## Dataset Format

Upload a folder with one subfolder per class:

```text
my_dataset/
  good_bolts/
    image_001.jpg
    image_002.jpg
  rusted_bolts/
    image_001.jpg
    image_002.jpg
```

Supported image extensions are `.jpg`, `.jpeg`, `.png`, `.webp`, and `.bmp`. By default, training requires at least two class folders and at least five readable images per class. Adjust these defaults in `.env` if needed.

## Configuration

Important `.env` values:

- `GROQ_API_KEY`: enables Groq-backed chat, dataset generation, and transcription.
- `APP_RUNTIME_DIR`: local artifact directory, default `.runtime`.
- `CNN_EPOCHS`: training epochs, default `10`.
- `CNN_BATCH_SIZE`: training batch size, default `32`.
- `CNN_IMAGE_SIZE`: image size, default `224`.
- `CNN_VALIDATION_SPLIT`: validation split, default `0.2`.
- `CNN_TEST_SPLIT`: test split, default `0.2`.
- `CNN_MIN_CLASSES`: minimum class folders, default `2`.
- `CNN_MIN_IMAGES_PER_CLASS`: minimum readable images per class, default `5`.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m compileall -q backend apps main.py
```

The tests mock AI and training where needed. They should not call Groq, scrape images, train TensorFlow models, or use camera hardware.

## Documentation

For a detailed explanation of the system components and workflow orchestration, please see the [Architectural Overview](docs/architecture.md).

## Troubleshooting

- Missing Groq key: add `GROQ_API_KEY` to `.env`, or continue with prepared dataset uploads.
- Invalid dataset: check class-folder structure and readable image counts.
- Camera unavailable: ensure `opencv-python` is installed and no other app is using the camera.
- Large models/datasets: generated artifacts are intentionally ignored by git and stored under `.runtime/`.
