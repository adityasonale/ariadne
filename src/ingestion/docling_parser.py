"""Docling-backed parser for every supported format.

Docling is imported lazily (on the first parse), so the rest of the package works without it installed.
Install on the target machine: CUDA/MPS torch first, then `pip install docling`.
"""

from __future__ import annotations

import logging
from importlib import metadata
from pathlib import Path
from typing import Any

from src.config import IngestionConfig
from src.ingestion.base import ParseResult
from src.models import Document

log = logging.getLogger(__name__)

# extension -> docling InputFormat name
DOCLING_FORMATS: dict[str, str] = {
    ".pdf": "PDF",
    ".docx": "DOCX",
    ".pptx": "PPTX",
    ".xlsx": "XLSX",
    ".html": "HTML", ".htm": "HTML", ".xhtml": "HTML",
    ".md": "MD",
    ".csv": "CSV",
    ".png": "IMAGE", ".jpg": "IMAGE", ".jpeg": "IMAGE", ".tif": "IMAGE",
    ".tiff": "IMAGE", ".bmp": "IMAGE", ".webp": "IMAGE",
}
PLAIN_TEXT = {".txt"}
SUPPORTED_EXTENSIONS = frozenset(DOCLING_FORMATS) | PLAIN_TEXT


class DoclingParser:
    def __init__(self, config: IngestionConfig):
        self.config = config
        self._converter: Any = None

    @property
    def fingerprint(self) -> str:
        c = self.config
        return f"docling-{_docling_version()}:ocr={int(c.do_ocr)}:table={c.table_mode}"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED_EXTENSIONS

    def parse(self, path: Path, doc_id: str) -> ParseResult:
        ext = path.suffix.lower()
        if ext in PLAIN_TEXT:
            text = path.read_text(encoding="utf-8", errors="replace")
            return ParseResult(self._document(path, doc_id, text, fmt="txt", pages=None))

        result = self._get_converter().convert(path, raises_on_error=True)
        ddoc = result.document
        return ParseResult(
            document=self._document(
                path, doc_id, ddoc.export_to_markdown(), fmt=DOCLING_FORMATS[ext].lower(), pages=ddoc.num_pages() or None
            ),
            native=ddoc.export_to_dict(),
        )

    def _document(self, path: Path, doc_id: str, text: str, fmt: str, pages: int | None) -> Document:
        return Document(
            doc_id=doc_id,
            source=str(path),
            text=text,
            metadata={"file_name": path.name, "format": fmt, "pages": pages, "parser": self.fingerprint},
        )

    def _get_converter(self) -> Any:
        if self._converter is None:
            self._converter = self._build_converter()
        return self._converter

    def _build_converter(self) -> Any:
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
            from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("Docling is not installed. Install torch for your GPU, then `pip install docling`.") from e
        try:
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        except ImportError:  # older docling releases
            from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions

        c = self.config
        accel = AcceleratorOptions(num_threads=c.num_threads, device=AcceleratorDevice(c.device))

        def pipeline_options(ocr: bool) -> Any:
            opts = PdfPipelineOptions()
            opts.accelerator_options = accel
            if c.artifacts_path is not None:   # local models instead of Hugging Face downloads
                opts.artifacts_path = c.artifacts_path
            opts.do_ocr = ocr
            opts.do_table_structure = True
            opts.table_structure_options.mode = (
                TableFormerMode.ACCURATE if c.table_mode == "accurate" else TableFormerMode.FAST
            )
            opts.table_structure_options.do_cell_matching = True
            return opts

        log.info("Building Docling converter (device=%s, ocr=%s, tables=%s)", c.device, c.do_ocr, c.table_mode)
        return DocumentConverter(
            allowed_formats=sorted({InputFormat[name] for name in DOCLING_FORMATS.values()}, key=lambda f: f.value),
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options(c.do_ocr)),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options(True)),  # images need OCR
            },
        )


def _docling_version() -> str:
    try:
        return metadata.version("docling")
    except metadata.PackageNotFoundError:
        return "missing"
