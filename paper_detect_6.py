"""
Text Coverage Analyzer
======================

This script analyzes text coverage in images and PDF files.

USAGE METHODS:

1. Command Line with file path:
   python text_analyzer.py "C:/path/to/your/file.jpg"
   python text_analyzer.py "/home/user/document.pdf" --visualize

2. Command Line - Interactive mode:
   python text_analyzer.py
   (Script will ask for file path and options)

3. Direct function call in code:
   analyzer = TextCoverageAnalyzer()
   results = analyzer.analyze_image("your_image.jpg")

SUPPORTED FORMATS: .jpg, .jpeg, .png, .bmp, .tiff, .pdf
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image
import pdf2image
import argparse
import os
from typing import Tuple, List, Dict

class TextCoverageAnalyzer:
    def __init__(self):
        """Initialize the text coverage analyzer."""
        # Configure Tesseract path if needed (Windows)
        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        pass
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better text detection."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return binary
    
    def detect_text_regions_ocr(self, image: np.ndarray) -> List[Dict]:
        """Detect text regions using OCR."""
        try:
            # Get bounding boxes of text
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            
            text_regions = []
            n_boxes = len(data['text'])
            
            for i in range(n_boxes):
                confidence = int(data['conf'][i])
                text = data['text'][i].strip()
                
                # Filter out low confidence and empty text
                if confidence > 30 and text:
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    text_regions.append({
                        'bbox': (x, y, w, h),
                        'text': text,
                        'confidence': confidence
                    })
            
            return text_regions
            
        except Exception as e:
            print(f"OCR Error: {e}")
            return []
    
    def detect_text_regions_contours(self, image: np.ndarray) -> List[Tuple]:
        """Detect text regions using contour detection."""
        # Preprocess image
        processed = self.preprocess_image(image)
        
        # Find contours
        contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_regions = []
        image_height, image_width = image.shape[:2]
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter contours by size and aspect ratio
            if (w > 10 and h > 10 and 
                w < image_width * 0.8 and h < image_height * 0.8 and
                0.1 < h/w < 10):  # Reasonable aspect ratio for text
                text_regions.append((x, y, w, h))
        
        return text_regions
    
    def detect_tables(self, image: np.ndarray) -> List[Dict]:
        """Detect table regions in the image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Detect vertical lines
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # Combine horizontal and vertical lines
        table_mask = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0.0)
        
        # Find table contours
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tables = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 100 and h > 50:  # Minimum table size
                # Check if table has content (not empty)
                table_region = gray[y:y+h, x:x+w]
                content_density = np.sum(table_region < 200) / (w * h)
                
                tables.append({
                    'bbox': (x, y, w, h),
                    'has_content': content_density > 0.1,
                    'content_density': content_density
                })
        
        return tables
    
    def calculate_text_coverage(self, image: np.ndarray, method: str = 'ocr') -> Dict:
        """Calculate text coverage percentage in the image."""
        image_height, image_width = image.shape[:2]
        total_area = image_width * image_height
        
        results = {
            'total_area': total_area,
            'text_area': 0,
            'table_area': 0,
            'empty_table_area': 0,
            'text_coverage_percent': 0.0,
            'meaningful_content_percent': 0.0,
            'details': {
                'text_regions': [],
                'tables': [],
                'method_used': method
            }
        }
        
        # Detect text regions
        if method == 'ocr':
            text_regions = self.detect_text_regions_ocr(image)
            text_area = sum(region['bbox'][2] * region['bbox'][3] for region in text_regions)
            results['details']['text_regions'] = text_regions
        else:
            text_regions = self.detect_text_regions_contours(image)
            text_area = sum(w * h for x, y, w, h in text_regions)
            results['details']['text_regions'] = [{'bbox': region} for region in text_regions]
        
        # Detect tables
        tables = self.detect_tables(image)
        table_area = sum(table['bbox'][2] * table['bbox'][3] for table in tables)
        empty_table_area = sum(
            table['bbox'][2] * table['bbox'][3] 
            for table in tables if not table['has_content']
        )
        filled_table_area = table_area - empty_table_area
        
        results['text_area'] = text_area
        results['table_area'] = table_area
        results['empty_table_area'] = empty_table_area
        results['details']['tables'] = tables
        
        # Calculate coverage percentages
        results['text_coverage_percent'] = (text_area / total_area) * 100
        results['meaningful_content_percent'] = ((text_area + filled_table_area) / total_area) * 100
        
        return results
    
    def analyze_image(self, image_path: str, method: str = 'ocr') -> Dict:
        """Analyze a single image file."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            return self.calculate_text_coverage(image, method)
            
        except Exception as e:
            return {'error': str(e)}
    
    def analyze_pdf(self, pdf_path: str, method: str = 'ocr') -> List[Dict]:
        """Analyze all pages of a PDF file."""
        try:
            # Convert PDF pages to images
            pages = pdf2image.convert_from_path(pdf_path, dpi=200)
            
            results = []
            for page_num, page in enumerate(pages):
                # Convert PIL image to OpenCV format
                image = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
                
                page_result = self.calculate_text_coverage(image, method)
                page_result['page_number'] = page_num + 1
                results.append(page_result)
            
            return results
            
        except Exception as e:
            return [{'error': str(e)}]
    
    def visualize_results(self, image_path: str, results: Dict, output_path: str = None):
        """Visualize text regions on the image."""
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image for visualization: {image_path}")
            return
        
        # Draw text regions in green
        for region in results['details']['text_regions']:
            bbox = region['bbox']
            x, y, w, h = bbox
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw tables in blue (filled) and red (empty)
        for table in results['details']['tables']:
            bbox = table['bbox']
            x, y, w, h = bbox
            color = (255, 0, 0) if table['has_content'] else (0, 0, 255)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        # Add text coverage info
        text = f"Text Coverage: {results['text_coverage_percent']:.1f}%"
        meaningful_text = f"Meaningful Content: {results['meaningful_content_percent']:.1f}%"
        
        cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(image, meaningful_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        if output_path:
            cv2.imwrite(output_path, image)
            print(f"Visualization saved to: {output_path}")
        else:
            cv2.imshow('Text Coverage Analysis', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

def quick_analyze(file_path: str, show_visualization: bool = False) -> None:
    """
    Quick analysis function for direct usage in code.
    
    Args:
        file_path: Path to image or PDF file
        show_visualization: Whether to show visual results
    """
    analyzer = TextCoverageAnalyzer()
    
    if file_path.lower().endswith('.pdf'):
        results = analyzer.analyze_pdf(file_path)
        print(f"\nPDF Analysis: {file_path}")
        for result in results:
            if 'error' not in result:
                print(f"Page {result['page_number']}: {result['meaningful_content_percent']:.1f}% meaningful content")
    else:
        results = analyzer.analyze_image(file_path)
        if 'error' not in results:
            print(f"\nImage Analysis: {file_path}")
            print(f"Text Coverage: {results['text_coverage_percent']:.1f}%")
            print(f"Meaningful Content: {results['meaningful_content_percent']:.1f}%")
            
            if show_visualization:
                analyzer.visualize_results(file_path, results)
        else:
            print(f"Error: {results['error']}")

# EXAMPLE USAGE:
# Uncomment the lines below and modify the path to test directly
# 
# if __name__ == "__main__":
#     # Quick test - just change the file path
#     quick_analyze("C:/Users/YourName/Documents/test_image.jpg", show_visualization=True)
#     
#     # Or run the full interactive version
#     main()

def main():
    parser = argparse.ArgumentParser(description='Analyze text coverage in images and PDFs')
    parser.add_argument('input_path', nargs='?', help='Path to image or PDF file')
    parser.add_argument('--method', choices=['ocr', 'contours'], default='ocr',
                       help='Method to use for text detection')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization of detected regions')
    parser.add_argument('--output', help='Output path for visualization')
    
    args = parser.parse_args()
    
    # If no input path provided, ask for it
    if not args.input_path:
        print("Text Coverage Analyzer")
        print("=" * 30)
        args.input_path = input("Enter the path to your image or PDF file: ").strip()
        
        if not args.input_path:
            print("No input file provided. Exiting.")
            return
        
        # Ask for method if not specified
        method_choice = input("Choose detection method (1 for OCR, 2 for Contours) [1]: ").strip()
        if method_choice == '2':
            args.method = 'contours'
        
        # Ask for visualization
        viz_choice = input("Do you want to see visualization? (y/n) [n]: ").strip().lower()
        if viz_choice in ['y', 'yes']:
            args.visualize = True
    
    analyzer = TextCoverageAnalyzer()
    
    # Determine file type and analyze
    if args.input_path.lower().endswith('.pdf'):
        results = analyzer.analyze_pdf(args.input_path, args.method)
        
        print(f"\nPDF Analysis Results for: {args.input_path}")
        print("=" * 50)
        
        total_meaningful = 0
        total_pages = len(results)
        
        for result in results:
            if 'error' in result:
                print(f"Error on page {result.get('page_number', '?')}: {result['error']}")
                continue
                
            page_num = result['page_number']
            text_coverage = result['text_coverage_percent']
            meaningful_coverage = result['meaningful_content_percent']
            total_meaningful += meaningful_coverage
            
            print(f"\nPage {page_num}:")
            print(f"  Text Coverage: {text_coverage:.1f}%")
            print(f"  Meaningful Content: {meaningful_coverage:.1f}%")
            print(f"  Text Regions: {len(result['details']['text_regions'])}")
            print(f"  Tables Found: {len(result['details']['tables'])}")
        
        if total_pages > 0:
            avg_meaningful = total_meaningful / total_pages
            print(f"\nAverage Meaningful Content: {avg_meaningful:.1f}%")
    
    else:
        # Single image analysis
        results = analyzer.analyze_image(args.input_path, args.method)
        
        if 'error' in results:
            print(f"Error: {results['error']}")
            return
        
        print(f"\nImage Analysis Results for: {args.input_path}")
        print("=" * 50)
        print(f"Text Coverage: {results['text_coverage_percent']:.1f}%")
        print(f"Meaningful Content: {results['meaningful_content_percent']:.1f}%")
        print(f"Text Regions: {len(results['details']['text_regions'])}")
        print(f"Tables Found: {len(results['details']['tables'])}")
        print(f"Method Used: {results['details']['method_used']}")
        
        if args.visualize:
            analyzer.visualize_results(args.input_path, results, args.output)

if __name__ == "__main__":
    main()