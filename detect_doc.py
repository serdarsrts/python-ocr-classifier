import pytesseract
from PIL import Image, ImageFilter, ImageOps
import sys
import os
from pdf2image import convert_from_path

# ---------------------------------------
# PREPROCESSING
# ---------------------------------------
def preprocess_image(img):
    # Convert to grayscale
    img = img.convert("L")

    # Increase contrast
    img = ImageOps.autocontrast(img)

    # Sharpen
    img = img.filter(ImageFilter.SHARPEN)

    # Binarize (threshold)
    img = img.point(lambda x: 255 if x > 140 else 0)

    return img

# ---------------------------------------
# OCR FUNCTION
# ---------------------------------------
def ocr_file(path):
    ext = path.lower().split(".")[-1]

    if ext == "pdf":
        pages = convert_from_path(path)
        img = pages[0]  # Use first page for preview
    else:
        img = Image.open(path)

    # Preprocess
    cleaned = preprocess_image(img)
    cleaned.save("cleaned_output.jpg")

    text = pytesseract.image_to_string(cleaned)
    return text

# ---------------------------------------
# DOCUMENT TYPE DETECTOR
# ---------------------------------------
def detect_document_type(text):
    t = text.lower()
    if "e-arşiv" in t or "e-arşiv fatura" in t:
        return "e-arsiv"
    if "e-fatura" in t or "efatura" in t:
        return "e-fatura"
    if "irsaliye" in t:
        return "irsaliye"
    if "ökc" in t or "okc" in t or "fis" in t:
        return "okc_fis"
    return "unknown"

# ---------------------------------------
# MAIN
# ---------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python detect_doc.py <file>")
        sys.exit(1)

    file_path = sys.argv[1]

    if not os.path.exists(file_path):
        print("File does not exist:", file_path)
        sys.exit(1)

    print("Cleaning + OCR…")
    text = ocr_file(file_path)

    print("\nOCR (first 500 chars):")
    print(text[:500])

    doc_type = detect_document_type(text)

    print("\nDetected type:", doc_type)

    with open("extracted_text.txt", "w", encoding="utf-8") as f:
        f.write(text)

    print("Saved cleaned_output.jpg and extracted_text.txt")

if __name__ == "__main__":
    main()
