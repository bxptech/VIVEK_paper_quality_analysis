import os
import cv2
import numpy as np
import easyocr

class EmptyPaperDetector:
    def __init__(self, languages=['en'], gpu=False):
        """
        Constructor to initialize the EasyOCR reader.
        """
        self.reader = easyocr.Reader(languages, gpu=gpu)
    
    def is_printed_text(self, result_entry):
        """
        Filters entries likely corresponding to printed text.
        """
        text = result_entry[1]
        confidence = result_entry[2]
        if confidence < 0.7:
            return False
        if not text.encode('ascii', errors='ignore').decode().isprintable():
            return False
        if len(text.strip()) < 2:
            return False
        if any(c in text for c in r'|_+[]{}<>`~^\\/'):
            return False
        if sum(c.isalpha() for c in text) < (0.5 * len(text)):
            return False
        return True

    def total_text_area(self, result, img_shape):
        """
        Sums up the area of printed text bounding boxes.
        """
        total_area = 0
        for entry in result:
            if self.is_printed_text(entry):
                pts = np.array(entry[0], dtype=np.int32)
                x, y, w, h = cv2.boundingRect(pts)
                total_area += (w * h)
        max_area = img_shape[0] * img_shape[1]
        return min(total_area, max_area)
    
    def process_image(self, image_path):
        """
        Processes the image, returning the text coverage and printing result.
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not open image: {image_path}")
            return None
        h, w = image.shape[:2]
        result = self.reader.readtext(image, detail=1, paragraph=False)
        covered_area = self.total_text_area(result, (h, w))
        total_area = h * w
        percentage = (covered_area / total_area) * 100
        if percentage > 10.0:
            decision = "Accepted"
        else:
            decision = "Rejected"
        print(decision)
        print(f"Text Coverage: {percentage:.2f}%")
        return {'coverage_percent': percentage, 'decision': decision}

def main():
    """
    Example usage of the EmptyPaperDetector class.
    """
    detector = EmptyPaperDetector()
    image_path = r"D:\vivek ai\paper_quality_test\test_image_3.jpg"  # Change this to your input image path
    
    if not os.path.exists(image_path):
        print(f"Image file not found: {image_path}")
        print("Please provide a valid image path.")
        return
    
    # Process the image
    results = detector.process_image(image_path)
    # results is a dict: {'coverage_percent': ..., 'decision': ...}
    # Use as needed

if __name__ == "__main__":
    main()