import fitz  # PyMuPDF
import sys

COVERAGE_THRESHOLD = 0.10  # 10%

def get_text_coverage(page):
    # Get page dimensions
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height

    # Get all text blocks
    blocks = page.get_text("blocks")
    text_area = 0
    for block in blocks:
        # block = (x0, y0, x1, y1, "text", block_no, block_type, ...)
        if block[4].strip():  # block[4] is the text string
            # block[0:4] = (x0, y0, x1, y1)
            x0, y0, x1, y1 = block[:4]
            rect_area = max(0, x1 - x0) * max(0, y1 - y0)
            text_area += rect_area
    # Prevent division by zero
    if page_area == 0:
        return 0
    return text_area / page_area  # Fractional coverage

def analyze_pdf(pdf_path):
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF: {e}")
        return

    total_pages = doc.page_count
    coverages = []

    for i, page in enumerate(doc, 1):
        cov = get_text_coverage(page)
        coverages.append(cov)
        print(f"Page {i:>3}: Text coverage: {cov*100:.2f}% {'✅' if cov >= COVERAGE_THRESHOLD else '❌'}")

    doc_coverage = sum(coverages) / total_pages if total_pages > 0 else 0
    print("\n====== PDF COVERAGE SUMMARY ======")
    print(f"Average text coverage: {doc_coverage*100:.2f}%")

    if doc_coverage < COVERAGE_THRESHOLD:
        print("❌ REJECTED: Less than 10% of the PDF area has meaningful content.")
    else:
        print("✅ ACCEPTED: Sufficient area covered by text.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_area_coverage.py file.pdf")
        sys.exit(1)
    pdf_path = sys.argv[1]
    analyze_pdf(pdf_path)