import fitz  # PyMuPDF
from typing import Union
from io import BytesIO

def extract_text_from_pdf(pdf_bytes: Union[bytes, BytesIO]) -> str:
    text = ""
    if isinstance(pdf_bytes, bytes):
        pdf_bytes = BytesIO(pdf_bytes)

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text
