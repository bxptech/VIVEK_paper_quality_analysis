import cv2
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import wordninja

def pdf_page_to_image(pdf_path, page_num=1):
    pages = convert_from_path(pdf_path, dpi=300)
    pil_image = pages[page_num]
    return np.array(pil_image)

def preprocess(img):
    if len(img.shape) == 2:
        gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return thresh

def is_real_word(text):
    # Use wordninja to split
    words = wordninja.split(text)
    # At least 1 sensible subword >2 chars, or word >4 chars (to rule out 'v', 'qp', etc.)
    return (len(words) >= 1 and all(len(w) > 2 for w in words)) or len(text) > 4

def get_text_areas(img):
    # Get text boxes from tesseract
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    n_boxes = len(d['level'])
    text_areas = []
    for i in range(n_boxes):
        text = d['text'][i].strip()
        # Filter scribbles, whitespace or non-words
        if len(text) < 2:
            continue
        if not any(c.isalnum() for c in text):
            continue
        if not is_real_word(text):
            continue
        (x, y, w, h) = (d['left'][i], d['top'][i], d['width'][i], d['height'][i])
        text_areas.append((x, y, w, h))
    return text_areas

def calculate_covered_ratio(img, text_areas):
    total_area = img.shape[0] * img.shape[1]
    mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    for (x, y, w, h) in text_areas:
        mask[y:y + h, x:x + w] = 255
    text_area = cv2.countNonZero(mask)
    covered_ratio = text_area / total_area
    return covered_ratio, mask

def analyze_image(image_path_or_pdf, is_pdf=False, page_num=0):
    if is_pdf:
        img = pdf_page_to_image(image_path_or_pdf, page_num)
    else:
        img = cv2.imread(image_path_or_pdf)
    processed = preprocess(img)
    text_areas = get_text_areas(processed)
    covered_ratio, mask = calculate_covered_ratio(processed, text_areas)
    print(f"Portion covered by real, readable text: {covered_ratio * 100:.2f}%")

    # Optional: save visualization
    vis = img.copy()
    for (x, y, w, h) in text_areas:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imwrite('text_coverage_visualization.png', vis)

    return covered_ratio

# ================================
# ---------- USAGE EXAMPLES ------- 
# ================================
# For an image file (e.g., 'sample.jpg'):
# analyze_image('sample.jpg')

# For a PDF file (e.g., first page of 'sample.pdf'):
# analyze_image('sample.pdf', is_pdf=True, page_num=0)
# ================================ 
analyze_image(r'D:\vivek ai\paper_quality_test\Iphoneinvoicev2.pdf', is_pdf=True)