import os
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
from typing import List
from document_classifier import DocumentClassifier


class OCRProcessor:
    def __init__(self, tesseract_path: str = None):
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        self.classifier = DocumentClassifier()

    def extract_text(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()

        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
            return self._extract_from_image(path)

        if ext == ".pdf":
            return self._extract_from_pdf(path)

        raise ValueError("Unsupported file type: " + ext)

    def _extract_from_image(self, image_path: str) -> str:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, lang="tur+eng")
        return text

    def _extract_from_pdf(self, pdf_path: str) -> str:
        pages = convert_from_path(pdf_path, dpi=300)
        text_parts: List[str] = []

        for page in pages:
            page_text = pytesseract.image_to_string(page, lang="tur+eng")
            text_parts.append(page_text)

        return "\n".join(text_parts)

    def classify_document(self, text: str) -> str:
        return self.classifier.classify(text)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ocr_classifier.py <file_path>")
        sys.exit(1)

    file_path = sys.argv[1]

    processor = OCRProcessor()
    extracted_text = processor.extract_text(file_path)
    doc_type = processor.classify_document(extracted_text)

    print("Detected document type:", doc_type)
    print("----------- TEXT -----------")
    print(extracted_text)
