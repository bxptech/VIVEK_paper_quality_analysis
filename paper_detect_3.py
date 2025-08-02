import os
import cv2
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from math import gcd

# --- Configuration ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
poppler_path = r"C:\Users\Lenovo\Downloads\Release-24.08.0-0\poppler-24.08.0\Library\bin"

# --- Detect text coverage from image ---
def get_written_text_coverage_from_image(image_path):
    image = cv2.imread(image_path)
    h_img, w_img = image.shape[:2]
    total_page_area = h_img * w_img
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    total_text_area = 0
    for i in range(len(data['text'])):
        if data['text'][i].strip() != "":
            w = data['width'][i]
            h = data['height'][i]
            total_text_area += w * h

    written_percent = (total_text_area / total_page_area) * 100
    return round(written_percent, 2)

# --- Detect from PDF ---
def get_written_text_coverage_from_pdf(pdf_path):
    images = convert_from_path(pdf_path, poppler_path=poppler_path)
    total_percent = 0
    for i, img in enumerate(images):
        temp_img = f"page_{i}.png"
        img.save(temp_img)
        percent = get_written_text_coverage_from_image(temp_img)
        total_percent += percent
        os.remove(temp_img)
    return round(total_percent / len(images), 2)

# --- Detect coverage based on file type ---
def detect_written_coverage(file_path):
    ext = os.path.splitext(file_path)[-1].lower()
    if ext in ['.jpg', '.jpeg', '.png']:
        return get_written_text_coverage_from_image(file_path)
    elif ext == '.pdf':
        return get_written_text_coverage_from_pdf(file_path)
    else:
        raise Exception(f"❌ Unsupported file format: {ext}")

# --- Ratio Calculation ---
def calculate_ratio(written_percent):
    blank_percent = round(100 - written_percent, 2)
    a = int(written_percent * 100)
    b = int(blank_percent * 100)
    divisor = gcd(a, b)
    return written_percent, blank_percent, a // divisor, b // divisor

# --- Main usage ---
file = r"D:\vivek ai\paper_quality_test\test_image.jpg"  # Your input file path
written_percent = detect_written_coverage(file)
written_percent, blank_percent, used_ratio, blank_ratio = calculate_ratio(written_percent)

# --- Final Output ---
print(f"\n📄 File: {os.path.basename(file)}")
print(f"📝 Written/Printed Text Content: {written_percent}%")
print(f"⬜ Blank Area: {blank_percent}%")
print(f"📊 Text : Blank Ratio = {used_ratio} : {blank_ratio}")
