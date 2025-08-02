import os
import cv2
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from docx import Document

# Path to Poppler bin
poppler_path = r"C:\Users\Lenovo\Downloads\Release-24.08.0-0\poppler-24.08.0\Library\bin"

# Set path to tesseract executable
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def get_text_coverage_from_image(image_path):
    image = cv2.imread(image_path)
    h_img, w_img = image.shape[:2]

    # Convert to gray
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Get bounding boxes of detected text
    boxes = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    total_text_area = 0
    for i in range(len(boxes['text'])):
        if boxes['text'][i].strip() != "":
            (x, y, w, h) = (boxes['left'][i], boxes['top'][i], boxes['width'][i], boxes['height'][i])
            total_text_area += w * h

    total_page_area = w_img * h_img
    text_coverage = (total_text_area / total_page_area) * 100
    return round(text_coverage, 2)

def get_text_coverage_from_pdf(pdf_path):
    images = convert_from_path(pdf_path, poppler_path=poppler_path)
    total_coverage = 0
    for i, img in enumerate(images):
        img_path = f"temp_page_{i}.png"
        img.save(img_path)
        coverage = get_text_coverage_from_image(img_path)
        total_coverage += coverage
        os.remove(img_path)
    avg_coverage = total_coverage / len(images)
    return round(avg_coverage, 2)

def get_text_coverage_from_docx(docx_path):
    doc = Document(docx_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text.strip() + " "
    total_words = len(text.strip().split())
    if total_words == 0:
        return 0.0
    elif total_words < 50:
        return 10.0
    elif total_words < 100:
        return 25.0
    elif total_words < 300:
        return 50.0
    else:
        return 80.0

def detect_coverage(file_path):
    ext = os.path.splitext(file_path)[-1].lower()
    if ext in ['.jpg', '.jpeg', '.png']:
        return get_text_coverage_from_image(file_path)
    elif ext == '.pdf':
        return get_text_coverage_from_pdf(file_path)
    elif ext == '.docx':
        return get_text_coverage_from_docx(file_path)
    else:
        raise Exception("Invalid type of file. Supported formats: .jpg, .jpeg, .png, .pdf, .docx")

# --- Usage ---

file = r"ss1.png"  # Change to your file path
used_percent = detect_coverage(file)
blank_percent = round(100 - used_percent, 2)

# Ratio (used : blank) in simplest form
from math import gcd
g = gcd(int(used_percent * 100), int(blank_percent * 100))
used_ratio = int(used_percent * 100 / g)
blank_ratio = int(blank_percent * 100 / g)

# Final Output
print(f"✅ File analyzed: {os.path.basename(file)}")
print(f"📄 Used area: {used_percent}%")
print(f"⬜ Blank area: {blank_percent}%")
print(f"📊 Ratio (Used : Blank) = {used_ratio} : {blank_ratio}")
