from __future__ import annotations

import io
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests
from icrawler import ImageDownloader
from icrawler.builtin import BingImageCrawler
from PIL import Image
from pydantic import BaseModel, Field

from backend.packages.llm import get_structured_chat_model
from backend.packages.prompts import template_keywords_generator_prompt, template_labels_generator_prompt

logger = logging.getLogger(__name__)


class Keywords(BaseModel):
    keywords_list: list[str] = Field(description="List of keywords containing key word with prefixes, suffixes, or adjectives.")


class Labels(BaseModel):
    labels_list: list[str] = Field(description="List of labels extracted from the user's query to use as dataset classes.")


@dataclass(frozen=True)
class DownloadedDataset:
    dataset_path: Path
    label_counts: dict[str, int]
    total_images: int


class PrefixNameDownloader(ImageDownloader):
    current_keyword = "default"

    def get_filename(self, task, default_ext):
        img_idx_str = f"{self.file_idx_offset:06d}"
        self.file_idx_offset += 1
        return f"{self.current_keyword}_{img_idx_str}.jpg"

    def download(self, task, default_ext, timeout=5, max_retry=3, **kwargs):
        url = task["file_url"]
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            image = Image.open(io.BytesIO(response.content))
            original_width, original_height = image.size
            if original_width < 128 or original_height < 128:
                raise ValueError("Image too small.")
            image = image.convert("RGB")
            image = image.resize((224, 224))

            filename = self.get_filename(task, default_ext)
            filepath = os.path.join(self.storage.root_dir, filename)
            image.save(filepath, "JPEG", quality=95)
        except Exception as exc:
            logger.warning("Could not download image from %s: %s", url, exc)


class DatasetDownloader:
    @staticmethod
    def _count_label_images(label_directory_path: Path) -> int:
        valid_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
        return sum(1 for file_path in label_directory_path.iterdir() if file_path.is_file() and file_path.suffix.lower() in valid_suffixes)

    def download(
        self,
        query: str,
        size: int = 250,
        dataset_name: str = "default_dataset",
        output_root: str | Path | None = None,
    ) -> DownloadedDataset:
        """Download and preprocess an image dataset locally."""

        root_dir_path = Path(output_root) if output_root else Path(tempfile.mkdtemp(prefix="generated-dataset-"))
        dataset_directory_path = root_dir_path / dataset_name
        dataset_directory_path.mkdir(parents=True, exist_ok=True)

        num_keywords = max(size // 25, 1)
        label_model = get_structured_chat_model(Labels)
        keywords_model = get_structured_chat_model(Keywords)
        labels = label_model.invoke(template_labels_generator_prompt.format(query=query))
        label_counts: dict[str, int] = {}

        for label in labels.labels_list:
            label_directory_path = dataset_directory_path / label
            label_directory_path.mkdir(parents=True, exist_ok=True)
            keywords = keywords_model.invoke(template_keywords_generator_prompt.format(key=label, num_keywords=num_keywords))
            for keyword in keywords.keywords_list:
                PrefixNameDownloader.current_keyword = keyword
                bing_crawler = BingImageCrawler(
                    downloader_threads=13,
                    downloader_cls=PrefixNameDownloader,
                    storage={"root_dir": str(label_directory_path)},
                )
                bing_crawler.crawl(keyword=keyword, filters=None, offset=0, max_num=25)
            label_counts[label] = self._count_label_images(label_directory_path)

        total_images = sum(label_counts.values())
        if total_images == 0:
            raise RuntimeError(
                "No images were downloaded for any label. Try a more specific query or check that image search is reachable."
            )

        empty_labels = [label for label, count in label_counts.items() if count == 0]
        if empty_labels:
            raise RuntimeError(
                "No images were downloaded for these labels: "
                + ", ".join(empty_labels)
                + ". Try simpler label names or a more specific dataset request."
            )

        return DownloadedDataset(
            dataset_path=dataset_directory_path,
            label_counts=label_counts,
            total_images=total_images,
        )


Dataset_downloader = DatasetDownloader
