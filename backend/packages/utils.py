import io
import os
import zipfile
from datetime import datetime
from pathlib import Path


def get_today_str() -> str:
    try:
        return datetime.now().strftime("%a %b %#d, %y")
    except ValueError:
        return datetime.now().strftime("%a %b %-d, %y")


def zip_folder(dataset_path: str):
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip:
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                full_path = os.path.join(root, file)
                relative_path = os.path.relpath(full_path, dataset_path)
                zip.write(full_path, relative_path)
    zip_buffer.seek(0)
    return zip_buffer


def zip_folder_to_file(dataset_path: str | Path, output_path: str | Path) -> Path:
    dataset_root = Path(dataset_path)
    archive_path = Path(output_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for full_path in dataset_root.rglob("*"):
            if full_path.is_file():
                relative_path = full_path.relative_to(dataset_root)
                zip_file.write(full_path, relative_path)

    return archive_path
