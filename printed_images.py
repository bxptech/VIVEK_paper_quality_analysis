import sys
from PIL import Image
import pytesseract

COVERAGE_THRESHOLD = 0.10  # 10%

def text_coverage_in_image(image_path, min_text_confidence=45):
    image = Image.open(image_path)
    image_area = image.width * image.height

    # Get all detected text boxes from pytesseract
    boxes = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    n_boxes = len(boxes['level'])
    text_area = 0
    
    for i in range(n_boxes):
        if int(boxes['conf'][i]) < min_text_confidence:
            continue  # skip weak-detected text (likely scribbles or noise)
        (x, y, w, h) = (boxes['left'][i], boxes['top'][i], boxes['width'][i], boxes['height'][i])
        # Count the area of this text box if it contains visible text
        if w > 3 and h > 3 and boxes['text'][i].strip() != '':
            text_area += w * h

    coverage = text_area / image_area if image_area > 0 else 0
    print(f"Text coverage: {coverage*100:.2f}%")
    if coverage < COVERAGE_THRESHOLD:
        print("❌ REJECTED: Less than 10% of the image contains real text.")
    else:
        print("✅ ACCEPTED: Sufficient printed/written text detected.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python image_text_coverage.py photo.jpg")
        sys.exit(1)
    text_coverage_in_image(sys.argv[1])