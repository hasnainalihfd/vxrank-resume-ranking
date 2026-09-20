import fitz  # PyMuPDF
import pdfplumber


def extract_text_from_pdf(pdf_path):
    text = ""

    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception:
        pass

    # pdfplumber as a fallback -- PyMuPDF comes back empty on some scanned
    # or oddly-encoded PDFs, pdfplumber occasionally catches what it misses
    if len(text.strip()) == 0:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception:
            pass

    return text.strip()