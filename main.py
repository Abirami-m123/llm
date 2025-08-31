# main.py

from fastapi import FastAPI, File, UploadFile, Form
from typing import List
from utils.pdf_loader import extract_text_from_pdf
from utils.vector_store import get_similar_chunks
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Optional: CORS for frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Hello from FastAPI!"}

@app.post("/hackrx/run")
async def process_pdf(pdf_file: UploadFile = File(...), questions: List[str] = Form(...)):
    try:
        contents = await pdf_file.read()
        pdf_text = extract_text_from_pdf(contents)
        answers = get_similar_chunks(pdf_text, questions)
        return {"answers": answers}
    except Exception as e:
        return {"error": str(e)}
