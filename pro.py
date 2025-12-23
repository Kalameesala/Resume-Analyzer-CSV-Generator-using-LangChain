import os
import zipfile
from io import BytesIO
from typing import TypedDict, List, Optional

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

GEMINI_API_KEY = os.getenv("gemini")
if not GEMINI_API_KEY:
    raise ValueError("gemini API key not found in .env file")

os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

class ResumeSchema(TypedDict):
    name: Optional[str]
    email: Optional[str]
    phone: Optional[str]
    skills: List[str]
    education: Optional[str]
    experience_summary: Optional[str]
    linkedin: Optional[str]
    github: Optional[str]

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0
)

parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_template("""
You are an AI resume analyzer.

Extract the following information from the resume text.
Return ONLY valid JSON in this exact structure:

{{
  "name": null,
  "email": null,
  "phone": null,
  "skills": [],
  "education": null,
  "experience_summary": null,
  "linkedin": null,
  "github": null
}}

Resume Text:
{resume_text}
""")

chain = prompt | llm | parser

def extract_text_from_pdf(file_bytes):
    reader = PdfReader(BytesIO(file_bytes))
    return " ".join(page.extract_text() or "" for page in reader.pages)

def extract_text_from_docx(file_bytes):
    doc = Document(BytesIO(file_bytes))
    return " ".join(p.text for p in doc.paragraphs)

def read_resumes_from_zip(zip_file):
    texts = []
    with zipfile.ZipFile(zip_file, "r") as z:
        for name in z.namelist():
            if name.lower().endswith(".pdf"):
                texts.append(extract_text_from_pdf(z.read(name)))
            elif name.lower().endswith(".docx"):
                texts.append(extract_text_from_docx(z.read(name)))
    return texts

def analyze_resume(resume_text) -> ResumeSchema:
    return chain.invoke({"resume_text": resume_text})

def save_to_csv(data):
    df = pd.DataFrame(data)
    df.to_csv("resume_analysis.csv", index=False)
    return "resume_analysis.csv"

st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("AI Resume Analyzer (Google Gemini)")
st.write("Upload a ZIP file containing resumes (PDF/DOCX)")

uploaded_zip = st.file_uploader("Upload ZIP", type=["zip"])

if uploaded_zip:
    with st.spinner("Analyzing resumes..."):
        texts = read_resumes_from_zip(uploaded_zip)
        results: List[ResumeSchema] = []

        for i, text in enumerate(texts, 1):
            try:
                results.append(analyze_resume(text))
            except Exception as e:
                st.error(f"Resume {i} failed: {e}")

        if results:
            csv_path = save_to_csv(results)

            st.success("Analysis complete!")

            with open(csv_path, "rb") as f:
                st.download_button(
                    "Download CSV",
                    f,
                    file_name="resume_analysis.csv",
                    mime="text/csv"
                )

            st.subheader("Extracted Resume Data (JSON Format)")
            st.json(results)

