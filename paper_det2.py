import cv2
import numpy as np
import os
from typing import Tuple, Optional

# Try to import pytesseract, but make it optional
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("Warning: pytesseract not available. OCR functionality will be disabled.")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

class EmptyPaperDetector:
    """
    A class to detect if an uploaded image contains empty paper.
    
    This detector performs the following steps:
    1. Detects paper regions in the image
    2. Analyzes the content within detected paper regions
    3. Determines if approximately 90% or more of the paper is empty
    """
    
    def __init__(self, tesseract_path: Optional[str] = None):
        """
        Initialize the detector.
        
        Args:
            tesseract_path: Path to tesseract executable (if not in PATH)
        """
        self.tesseract_available = TESSERACT_AVAILABLE
        
        if tesseract_path and TESSERACT_AVAILABLE:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        elif tesseract_path and not TESSERACT_AVAILABLE:
            print("Warning: tesseract_path provided but pytesseract is not installed.")
            
        # Test tesseract availability
        if TESSERACT_AVAILABLE:
            try:
                pytesseract.get_tesseract_version()
            except Exception:
                self.tesseract_available = False
                print("Warning: Tesseract not found in PATH. OCR functionality disabled.")
    
    def detect_paper_region(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect the paper region in the image using contour detection.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Tuple of (paper_found, cropped_paper, paper_contour)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive thresholding to handle varying lighting conditions
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # Look for the largest rectangular contour (likely the paper)
        for contour in contours:
            # Approximate the contour to a polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if the contour has 4 vertices (rectangular)
            if len(approx) == 4:
                area = cv2.contourArea(contour)
                
                # Check if the area is reasonable (not too small)
                image_area = image.shape[0] * image.shape[1]
                if area > 0.1 * image_area:  # At least 10% of image area
                    # Extract the paper region
                    paper_region = self._extract_paper_region(image, approx)
                    return True, paper_region, approx
        
        # If no clear paper region found, use the entire image
        return False, image, None
    
    def _extract_paper_region(self, image: np.ndarray, contour: np.ndarray) -> np.ndarray:
        """
        Extract and perspective-correct the paper region.
        
        Args:
            image: Original image
            contour: Contour points of the paper
            
        Returns:
            Perspective-corrected paper region
        """
        # Reshape contour points
        points = contour.reshape(4, 2)
        
        # Order points: top-left, top-right, bottom-right, bottom-left
        rect = np.zeros((4, 2), dtype=np.float32)
        
        # Sum and difference to find corners
        s = points.sum(axis=1)
        diff = np.diff(points, axis=1)
        
        rect[0] = points[np.argmin(s)]      # Top-left
        rect[2] = points[np.argmax(s)]      # Bottom-right
        rect[1] = points[np.argmin(diff)]   # Top-right
        rect[3] = points[np.argmax(diff)]   # Bottom-left
        
        # Calculate dimensions for the output image
        width_a = np.sqrt(((rect[2][0] - rect[3][0]) ** 2) + ((rect[2][1] - rect[3][1]) ** 2))
        width_b = np.sqrt(((rect[1][0] - rect[0][0]) ** 2) + ((rect[1][1] - rect[0][1]) ** 2))
        width = max(int(width_a), int(width_b))
        
        height_a = np.sqrt(((rect[1][0] - rect[2][0]) ** 2) + ((rect[1][1] - rect[2][1]) ** 2))
        height_b = np.sqrt(((rect[0][0] - rect[3][0]) ** 2) + ((rect[0][1] - rect[3][1]) ** 2))
        height = max(int(height_a), int(height_b))
        
        # Define destination points for perspective transformation
        dst = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)
        
        # Apply perspective transformation
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, matrix, (width, height))
        
        return warped
    
    def analyze_paper_content(self, paper_image: np.ndarray) -> Tuple[bool, dict]:
        """
        Analyze the content of the paper region to determine if it's empty.
        Only considers TEXT content for emptiness determination.
        
        Args:
            paper_image: Cropped paper region image
            
        Returns:
            Tuple of (is_empty, analysis_results)
        """
        analysis_results = {
            'text_detected': False,
            'text_confidence': 0.0,
            'text_coverage_ratio': 0.0,
            'line_structure_detected': False,
            'grid_pattern_detected': False,
            'edge_text_detected': False,
            'scribble_detected': False,
            'table_structure_detected': False,
            'visual_content_ratio': 0.0,
            'structure_score': 0.0,
            'is_empty': False
        }
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(paper_image, cv2.COLOR_BGR2GRAY)
        
        # 1. OCR-based text detection and coverage analysis
        text_detected, text_confidence, text_coverage = self._detect_and_measure_text_content(gray)
        analysis_results['text_detected'] = text_detected
        analysis_results['text_confidence'] = text_confidence
        analysis_results['text_coverage_ratio'] = text_coverage
        
        # 2. Detect structural content (for information only, not for emptiness)
        line_detected, grid_detected, structure_score = self._detect_structural_content(gray)
        analysis_results['line_structure_detected'] = line_detected
        analysis_results['grid_pattern_detected'] = grid_detected
        analysis_results['structure_score'] = structure_score
        
        # 3. Detect table structures
        table_detected = self._detect_table_structure(gray)
        analysis_results['table_structure_detected'] = table_detected
        
        # 4. Detect edge text (part of text analysis)
        edge_text_detected = self._detect_edge_text(gray)
        analysis_results['edge_text_detected'] = edge_text_detected
        
        # 5. Detect scribbles/handwriting (for information only)
        scribble_detected = self._detect_scribble_content(gray)
        analysis_results['scribble_detected'] = scribble_detected
        
        # 6. Visual content analysis (for information only)
        visual_ratio = self._analyze_visual_content_improved(gray)
        analysis_results['visual_content_ratio'] = visual_ratio
        
        # 7. ONLY TEXT CONTENT determines if paper is empty
        # Combine OCR text coverage with edge text detection
        total_text_coverage = text_coverage
        if edge_text_detected:
            total_text_coverage += 0.05  # Bonus for edge text
        
        # Paper is empty if text coverage is less than 10%
        is_empty = total_text_coverage < 0.1
        analysis_results['is_empty'] = is_empty
        
        return is_empty, analysis_results
    
    def _detect_and_measure_text_content(self, gray_image: np.ndarray) -> Tuple[bool, float, float]:
        """
        Detect text content using OCR and measure its coverage area with realistic accuracy.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Tuple of (text_found, confidence_score, text_coverage_ratio)
        """
        # If Tesseract is not available, use alternative text detection
        if not self.tesseract_available:
            print("Tesseract not available - using enhanced visual text pattern detection")
            return self._detect_text_patterns_visually(gray_image)
            
        try:
            # Enhanced preprocessing for better OCR results
            # 1. Denoise the image
            denoised = cv2.bilateralFilter(gray_image, 9, 75, 75)
            
            # 2. Enhance contrast moderately
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(denoised)
            
            # 3. Apply threshold to get binary image
            _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Use Tesseract to detect text with bounding box information
            config = '--psm 6 --oem 3'
            data = pytesseract.image_to_data(thresh, config=config, output_type=pytesseract.Output.DICT)
            
            # Calculate text area coverage accurately
            text_area = 0
            valid_text_blocks = 0
            total_chars = 0
            
            for i, conf in enumerate(data['conf']):
                if int(conf) > 30 and data['text'][i].strip():  # Good confidence only
                    w = data['width'][i]
                    h = data['height'][i]
                    text_length = len(data['text'][i].strip())
                    
                    if w > 0 and h > 0 and text_length > 0:
                        # Use actual bounding box area (no inflated padding)
                        actual_area = w * h
                        text_area += actual_area
                        valid_text_blocks += 1
                        total_chars += text_length
            
            # Calculate text coverage ratio without artificial inflation
            total_image_area = gray_image.shape[0] * gray_image.shape[1]
            text_coverage_ratio = text_area / total_image_area if total_image_area > 0 else 0
            
            # NO correction factors - use actual measurements
            
            # Calculate overall confidence
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 30]
            text_blocks = [text for text in data['text'] if text.strip()]
            
            if confidences and text_blocks and valid_text_blocks > 0:
                avg_confidence = sum(confidences) / len(confidences)
                text_found = avg_confidence > 30 and total_chars > 3
                return text_found, avg_confidence, text_coverage_ratio
            
            return False, 0.0, 0.0
            
        except Exception as e:
            print(f"OCR error: {e}")
            # Fallback to visual detection if OCR fails
            return self._detect_text_patterns_visually(gray_image)
    
    def _detect_text_patterns_visually(self, gray_image: np.ndarray) -> Tuple[bool, float, float]:
        """
        Improved fallback method to detect text patterns when OCR is not available.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Tuple of (text_found, confidence_score, text_coverage_ratio)
        """
        h, w = gray_image.shape
        
        # Use adaptive threshold as primary method (works best for forms/tables)
        thresh = cv2.adaptiveThreshold(gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 15, 8)
        
        # Remove small noise
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_small)
        
        # Find text-like contours with strict criteria
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_like_contours = []
        total_text_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            # Strict size range for actual text (not table lines)
            if 20 < area < 2000:  # Reasonable text character size
                x, y, w_cont, h_cont = cv2.boundingRect(contour)
                aspect_ratio = w_cont / h_cont if h_cont > 0 else 0
                
                # Strict criteria for text characters
                if (0.2 < aspect_ratio < 5.0 and      # Text-like aspect ratio
                    5 <= h_cont <= 50 and             # Reasonable text height
                    3 <= w_cont <= 100 and            # Reasonable text width
                    w_cont * h_cont >= area * 0.4):   # Good fill ratio
                    
                    text_like_contours.append(contour)
                    total_text_area += area
        
        # Calculate text coverage WITHOUT inflated correction factors
        total_area = h * w
        text_coverage_ratio = total_text_area / total_area if total_area > 0 else 0
        
        # Only apply minimal correction for very dense text areas
        if len(text_like_contours) > 100:  # Very dense text
            text_coverage_ratio *= 1.1  # Only 10% boost
        
        # Strict maximum cap
        text_coverage_ratio = min(text_coverage_ratio, 0.5)
        
        # Determine if text is present
        text_found = (len(text_like_contours) >= 10 and text_coverage_ratio > 0.02)
        confidence = min(len(text_like_contours) * 3, 100)  # More conservative confidence
        
        return text_found, confidence, text_coverage_ratio
    
    def _detect_structural_content(self, gray_image: np.ndarray) -> Tuple[bool, bool, float]:
        """
        Detect structural elements like lines, grids, and form layouts.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Tuple of (line_detected, grid_detected, structure_score)
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray_image, (3, 3), 0)
        
        # Edge detection to find lines
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        
        # Detect horizontal and vertical lines using HoughLinesP
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=100, maxLineGap=10)
        
        horizontal_lines = []
        vertical_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate angle to determine if line is horizontal or vertical
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                if angle < 10 or angle > 170:  # Horizontal lines
                    horizontal_lines.append(line)
                elif 80 < angle < 100:  # Vertical lines
                    vertical_lines.append(line)
        
        # Determine if we have significant line structure
        line_detected = len(horizontal_lines) >= 3 or len(vertical_lines) >= 3
        
        # Detect grid pattern (both horizontal and vertical lines)
        grid_detected = len(horizontal_lines) >= 3 and len(vertical_lines) >= 3
        
        # Calculate structure score based on line density
        total_lines = len(horizontal_lines) + len(vertical_lines)
        image_area = gray_image.shape[0] * gray_image.shape[1]
        structure_score = min(total_lines / 20.0, 1.0)  # Normalize to 0-1
        
        # Boost score if we detect grid pattern
        if grid_detected:
            structure_score = min(structure_score + 0.3, 1.0)
        
        return line_detected, grid_detected, structure_score
    
    def _detect_table_structure(self, gray_image: np.ndarray) -> bool:
        """
        Detect table structures in the image.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Boolean indicating if table structure is detected
        """
        # Apply edge detection
        edges = cv2.Canny(gray_image, 50, 150)
        
        # Detect horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        
        # Extract horizontal and vertical lines
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
        
        # Count line intersections (table cells)
        intersections = cv2.bitwise_and(horizontal_lines, vertical_lines)
        
        # If we have significant intersections, it's likely a table
        intersection_count = cv2.countNonZero(intersections)
        
        return intersection_count > 50  # Threshold for table detection
    
    def _detect_scribble_content(self, gray_image: np.ndarray) -> bool:
        """
        Detect handwritten scribbles or drawings.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Boolean indicating if scribbles are detected
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray_image, (3, 3), 0)
        
        # Apply adaptive threshold
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        scribble_indicators = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Ignore very small contours
                # Calculate contour properties
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    
                    # Check for irregular shapes (scribbles tend to be irregular)
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    if hull_area > 0:
                        solidity = area / hull_area
                        
                        # Scribbles tend to have low circularity and solidity
                        if circularity < 0.3 and solidity < 0.8:
                            scribble_indicators += 1
        
        return scribble_indicators >= 3  # Multiple irregular shapes suggest scribbles
    
    def _detect_edge_text(self, gray_image: np.ndarray) -> bool:
        """
        Detect text along the edges/margins of the paper (common in forms).
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Boolean indicating if edge text is detected
        """
        h, w = gray_image.shape
        edge_width = min(w // 10, 50)  # 10% of width or 50 pixels, whichever is smaller
        edge_height = min(h // 10, 50)  # 10% of height or 50 pixels, whichever is smaller
        
        # Extract edge regions
        top_edge = gray_image[:edge_height, :]
        bottom_edge = gray_image[-edge_height:, :]
        left_edge = gray_image[:, :edge_width]
        right_edge = gray_image[:, -edge_width:]
        
        edge_regions = [top_edge, bottom_edge, left_edge, right_edge]
        
        # Check each edge for text-like patterns
        edge_text_count = 0
        
        for edge in edge_regions:
            # Apply threshold to detect dark text on light background
            _, thresh = cv2.threshold(edge, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Find contours in the edge region
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Count contours that could be text
            text_like_contours = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if 20 < area < 2000:  # Size range typical for text characters
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.1 < aspect_ratio < 5.0:  # Reasonable aspect ratio for text
                        text_like_contours += 1
            
            if text_like_contours >= 3:  # If we find several text-like shapes
                edge_text_count += 1
        
        # Consider edge text detected if found in at least 2 edges
        return edge_text_count >= 2
        """
        Detect text along the edges/margins of the paper (common in forms).
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Boolean indicating if edge text is detected
        """
        h, w = gray_image.shape
        edge_width = min(w // 10, 50)  # 10% of width or 50 pixels, whichever is smaller
        edge_height = min(h // 10, 50)  # 10% of height or 50 pixels, whichever is smaller
        
        # Extract edge regions
        top_edge = gray_image[:edge_height, :]
        bottom_edge = gray_image[-edge_height:, :]
        left_edge = gray_image[:, :edge_width]
        right_edge = gray_image[:, -edge_width:]
        
        edge_regions = [top_edge, bottom_edge, left_edge, right_edge]
        
        # Check each edge for text-like patterns
        edge_text_count = 0
        
        for edge in edge_regions:
            # Apply threshold to detect dark text on light background
            _, thresh = cv2.threshold(edge, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Find contours in the edge region
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Count contours that could be text
            text_like_contours = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if 20 < area < 2000:  # Size range typical for text characters
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.1 < aspect_ratio < 5.0:  # Reasonable aspect ratio for text
                        text_like_contours += 1
            
            if text_like_contours >= 3:  # If we find several text-like shapes
                edge_text_count += 1
        
        # Consider edge text detected if found in at least 2 edges
        return edge_text_count >= 2
    
    def _analyze_visual_content_improved(self, gray_image: np.ndarray) -> float:
        """
        Improved visual content analysis that better detects structured content.
        
        Args:
            gray_image: Grayscale image of paper
            
        Returns:
            Ratio of content (0.0 to 1.0)
        """
        # Apply different preprocessing techniques for different types of content
        
        # 1. Standard threshold for general content
        _, thresh1 = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 2. Adaptive threshold for varied lighting (better for forms)
        thresh2 = cv2.adaptiveThreshold(gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        # 3. More sensitive threshold for light printed content
        _, thresh3 = cv2.threshold(gray_image, 200, 255, cv2.THRESH_BINARY_INV)
        
        # Combine all thresholds to capture different types of content
        combined_thresh = cv2.bitwise_or(thresh1, cv2.bitwise_or(thresh2, thresh3))
        
        # Remove very small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(combined_thresh, cv2.MORPH_OPEN, kernel)
        
        # Count content pixels
        content_pixels = cv2.countNonZero(cleaned)
        total_pixels = gray_image.shape[0] * gray_image.shape[1]
        
        content_ratio = content_pixels / total_pixels
        
        return content_ratio
    
    def process_image(self, image_path: str) -> dict:
        """
        Main function to process an image and determine if it contains empty paper.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary with analysis results
        """
        try:
            # Load the image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Detect paper region
            paper_found, paper_region, paper_contour = self.detect_paper_region(image)
            
            # Analyze the paper content
            is_empty, analysis_results = self.analyze_paper_content(paper_region)
            
            # Compile final results
            results = {
                'image_path': image_path,
                'paper_detected': paper_found,
                'paper_is_empty': is_empty,
                'confidence_empty': 1.0 - analysis_results['text_coverage_ratio'],
                'analysis_details': analysis_results
            }
            
            return results
            
        except Exception as e:
            return {
                'image_path': image_path,
                'error': str(e),
                'paper_detected': False,
                'paper_is_empty': None
            }


def main():
    """
    Example usage of the EmptyPaperDetector class. 
    """
    # Initialize the detector
    detector = EmptyPaperDetector()
    
    # Example usage - replace with your image path
    image_path = r"image.png"  # Change this to your input image path
    
    if not os.path.exists(image_path):
        print(f"Image file not found: {image_path}")
        print("Please provide a valid image path.")
        return
    
    # Process the image
    results = detector.process_image(image_path)
    
    # Print results
    print("\n" + "="*50)
    print("EMPTY PAPER DETECTION RESULTS")
    print("="*50)
    
    if 'error' in results:
        print(f"Error: {results['error']}")
        return
    
    print(f"Image: {results['image_path']}")
    print(f"Paper detected: {results['paper_detected']}")
    print(f"Paper is empty: {results['paper_is_empty']}")
    print(f"Confidence (empty): {results['confidence_empty']:.2%}")
    
    # Detailed analysis
    details = results['analysis_details']
    print(f"\nDetailed Analysis:")
    print(f"  Text detected: {details['text_detected']}")
    print(f"  Text confidence: {details['text_confidence']:.1f}%")
    print(f"  Text coverage ratio: {details['text_coverage_ratio']:.2%}")
    print(f"  Line structure detected: {details['line_structure_detected']}")
    print(f"  Grid pattern detected: {details['grid_pattern_detected']}")
    print(f"  Table structure detected: {details['table_structure_detected']}")
    print(f"  Scribble detected: {details['scribble_detected']}")
    print(f"  Edge text detected: {details['edge_text_detected']}")
    print(f"  Visual content ratio: {details['visual_content_ratio']:.2%}")
    print(f"  Structure score: {details['structure_score']:.2f}")
    
    # Final verdict - ONLY based on text content
    if results['paper_is_empty']:
        print(f"\nVERDICT: The paper appears to be EMPTY (text coverage < 10%)")
        print(f"   Text Coverage: {details['text_coverage_ratio']:.2%}")
    else:
        print(f"\nVERDICT: The paper appears to have TEXT CONTENT (text coverage >= 10%)")
        print(f"   Text Coverage: {details['text_coverage_ratio']:.2%}")
        
    # Show what other content was detected (but didn't affect emptiness decision)
    print(f"\nOTHER DETECTED CONTENT (informational only):")
    detected_features = []
    if details['grid_pattern_detected']:
        detected_features.append("Grid/table structure")
    if details['line_structure_detected']:
        detected_features.append("Line structures")
    if details['table_structure_detected']:
        detected_features.append("Table layout")
    if details['scribble_detected']:
        detected_features.append("Scribbles/drawings")
    if details['visual_content_ratio'] > 0.05:
        detected_features.append(f"Visual elements ({details['visual_content_ratio']:.1%})")
        
    if detected_features:
        for feature in detected_features:
            print(f"   - {feature}")
    else:
        print(f"   - No structural elements detected")
        
    print(f"\nNOTE: Only TEXT content determines if paper is empty or not.")


if __name__ == "__main__":
    main()