import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import requests
from dotenv import load_dotenv


class OCRServiceClient:
    """HTTP client for the OCR service endpoint."""

    def __init__(
        self,
        url: Optional[str] = None,
        timeout: Optional[float] = None,
        file_field: Optional[str] = None,
    ) -> None:
        self.url = url or os.getenv("OCR_URL", "")
        if not self.url:
            raise ValueError("OCR_URL is required.")

        timeout_env = os.getenv("OCR_TIMEOUT", "30")
        self.timeout = float(timeout if timeout is not None else timeout_env)
        self.file_field = file_field or os.getenv("OCR_FILE_FIELD", "file")

    def ocr_image(self, image_bytes: bytes, filename: str = "page.png") -> List[str]:
        files = {
            self.file_field: (filename, image_bytes, "image/png"),
        }
        response = requests.post(self.url, files=files, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        return self._extract_rec_texts(payload)

    @staticmethod
    def _extract_rec_texts(payload: object) -> List[str]:
        lines: List[str] = []
        if not isinstance(payload, list):
            return lines

        for item in payload:
            if not isinstance(item, dict):
                continue
            rec_texts = item.get("rec_texts")
            if not isinstance(rec_texts, list):
                continue
            for text in rec_texts:
                if text is None:
                    continue
                text_str = str(text).strip()
                if text_str:
                    lines.append(text_str)

        return lines


class PDFOCRTool:
    """Convert PDF pages to images, call OCR service, and output text."""

    def __init__(self, client: OCRServiceClient) -> None:
        self.client = client

    def pdf_to_text(
        self,
        pdf_path: str | Path,
        output_txt_path: Optional[str | Path] = None,
        dpi: int = 200,
        max_workers: int = 4,
    ) -> str:
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_file}")
        if pdf_file.suffix.lower() != ".pdf":
            raise ValueError(f"Input must be a PDF file: {pdf_file}")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")

        page_images: List[Tuple[int, bytes, str]] = []
        with fitz.open(pdf_file) as doc:
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                image_bytes = pix.tobytes("png")
                page_images.append(
                    (i + 1, image_bytes, f"{pdf_file.stem}_page_{i + 1}.png")
                )

        if not page_images:
            full_text = ""
        else:
            workers = min(max_workers, len(page_images))
            print(f"Starting OCR with {workers} worker(s) for {len(page_images)} page(s).")

            page_text_map: Dict[int, str] = {}
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_page = {
                    executor.submit(self.client.ocr_image, image_bytes, filename): page_no
                    for page_no, image_bytes, filename in page_images
                }
                for future in as_completed(future_to_page):
                    page_no = future_to_page[future]
                    try:
                        page_lines = future.result()
                    except Exception as exc:
                        raise RuntimeError(f"OCR failed on page {page_no}: {exc}") from exc
                    page_text_map[page_no] = "\n".join(page_lines).strip()
                    print(f"Finished OCR page {page_no}/{len(page_images)}")

            all_pages_text = [
                f"===== Page {page_no} =====\n{page_text_map.get(page_no, '')}"
                for page_no in range(1, len(page_images) + 1)
            ]
            full_text = "\n\n".join(all_pages_text).strip() + "\n"

        if output_txt_path:
            output_file = Path(output_txt_path)
        else:
            output_file = pdf_file.with_suffix(".txt")

        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(full_text, encoding="utf-8")
        return full_text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Call OCR service to convert a PDF file into TXT."
    )
    parser.add_argument("pdf", help="Input PDF path")
    parser.add_argument(
        "-o",
        "--output",
        help="Output TXT path. Defaults to same name as PDF in the same folder.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Render DPI for PDF pages before OCR (default: 200).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("OCR_MAX_WORKERS", "4")),
        help="Concurrent OCR worker threads (default: OCR_MAX_WORKERS or 4).",
    )
    return parser


def main() -> None:
    load_dotenv()
    parser = build_arg_parser()
    args = parser.parse_args()

    client = OCRServiceClient()
    tool = PDFOCRTool(client)
    output_text = tool.pdf_to_text(
        pdf_path=args.pdf,
        output_txt_path=args.output,
        dpi=args.dpi,
        max_workers=args.workers,
    )
    print(f"OCR done. Output chars: {len(output_text)}")


if __name__ == "__main__":
    main()


# python src/ocr/ocr_tool.py .\data\raw\附件二：投标文件.pdf -o .\data\ocr\附件二：投标文件.txt
