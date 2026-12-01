import fitz  # PyMuPDF
import logging
from ocr_engine import extract_text_from_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text(uploaded_file) -> str:
    """Routes PDFs to PyMuPDF and images (JPG/PNG) to the custom CNN OCR engine."""
    filename = getattr(uploaded_file, "name", "").lower()

    if filename.endswith((".png", ".jpg", ".jpeg")):
        logger.info(f"Routing image '{filename}' to Custom CNN OCR.")
        return extract_text_from_image(uploaded_file)

    text_content = []
    try:
        if isinstance(uploaded_file, (str, bytes)):
            doc = fitz.open(uploaded_file)
        else:
            pdf_bytes = uploaded_file.read()
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        logger.info(f"Opened PDF with {len(doc)} pages.")
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            page_text = page.get_text("text")
            if page_text.strip():
                text_content.append(page_text)
        doc.close()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise ValueError(f"Failed to process PDF: {str(e)}")

    extracted_text = "\n\n".join(text_content).strip()
    if not extracted_text:
        raise ValueError("The PDF contains no extractable text. It might be scanned or empty.")
    return extracted_text
