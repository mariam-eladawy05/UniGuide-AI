"""
UniGuide AI - Data Preprocessing Module

Extracts, cleans, chunks, validates, and exports
University of Florida undergraduate catalog text.

All chunks preserve their original physical PDF
page numbers for citation accuracy.
"""

from pathlib import Path
import json
import re
import unicodedata

import pymupdf


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PDF_PATH = ROOT / "data/raw/UF_Catalog_2025_2026.pdf"

CHUNKS_PATH = ROOT / "data/processed/chunks.json"

DOCUMENT_NAME = "UF Undergraduate Catalog 2025-2026"

ACADEMIC_YEAR = "2025-2026"

CHUNK_SIZE = 250
CHUNK_OVERLAP = 40

SECTION_RANGES = [
    (23, 27, "Admission and Readmission"),
    (1829, 1892, "Academic Policies and Student Information"),
    (1893, 1920, "Academic Regulations"),
    (1921, 1935, "Dates, Deadlines and Student Services")
]

SELECTED_PAGES = [
    page
    for start, end, section in SECTION_RANGES
    for page in range(start, end + 1)
]


# ==========================================
# 2. Section Classification
# ==========================================

def get_section(page_number):

    for start, end, section in SECTION_RANGES:

        if start <= page_number <= end:
            return section

    return "Unknown"


# ==========================================
# 3. PDF Extraction
# ==========================================

def extract_pages(pdf_path=PDF_PATH):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    raw_pages = []

    with pymupdf.open(pdf_path) as doc:

        if len(doc) < max(SELECTED_PAGES):
            raise ValueError("PDF has insufficient pages")

        for page_number in SELECTED_PAGES:

            text = doc[page_number - 1].get_text()

            raw_pages.append({
                "page": page_number,
                "section": get_section(page_number),
                "text": text
            })

    return raw_pages


# ==========================================
# 4. Text Cleaning
# ==========================================

def clean_text(text, page_number):

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(
        r"(?m)^\s*\d{4}\s*[-–]\s*\d{4}\s+UF UGRD Catalog\s*$",
        "",
        text
    )

    lines = text.splitlines()

    nonempty = [
        i for i, line in enumerate(lines)
        if line.strip()
    ]

    boundary_indices = set(
        nonempty[:3] + nonempty[-3:]
    )

    lines = [
        line for i, line in enumerate(lines)
        if not (
            i in boundary_indices
            and line.strip() == str(page_number)
        )
    ]

    text = "\n".join(lines)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_pages(raw_pages):

    return [
        {
            "page": page["page"],
            "section": page["section"],
            "text": clean_text(
                page["text"],
                page["page"]
            )
        }
        for page in raw_pages
    ]


# ==========================================
# 5. Text Chunking
# ==========================================

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunks.append(
            " ".join(words[start:end])
        )

        if end == len(words):
            break

        start = end - overlap

    return chunks


# ==========================================
# 6. Generate Knowledge Base
# ==========================================

def generate_chunks(cleaned_pages):

    all_chunks = []

    for page in cleaned_pages:

        page_chunks = chunk_text(page["text"])

        for index, chunk in enumerate(
            page_chunks,
            start=1
        ):

            all_chunks.append({
                "chunk_id": f"UF_{page['page']}_{index:03d}",
                "document": DOCUMENT_NAME,
                "academic_year": ACADEMIC_YEAR,
                "page": page["page"],
                "section": page["section"],
                "text": chunk
            })

    return all_chunks


# ==========================================
# 7. Dataset Validation
# ==========================================

def validate_chunks(chunks, cleaned_pages):

    required_fields = {
        "chunk_id",
        "document",
        "academic_year",
        "page",
        "section",
        "text"
    }

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert chunks, "No chunks generated"

    assert len(ids) == len(set(ids)), \
        "Duplicate chunk IDs"

    assert all(
        set(chunk.keys()) == required_fields
        for chunk in chunks
    ), "Invalid metadata"

    assert all(
        chunk["text"].strip()
        for chunk in chunks
    ), "Empty chunks"

    assert all(
        len(chunk["text"].split()) <= CHUNK_SIZE
        for chunk in chunks
    ), "Chunk size exceeded"

    covered_pages = {
        chunk["page"] for chunk in chunks
    }

    assert covered_pages == set(SELECTED_PAGES), \
        "Incorrect page coverage"

    for page in cleaned_pages:

        page_chunks = [
            chunk["text"].split()
            for chunk in chunks
            if chunk["page"] == page["page"]
        ]

        reconstructed = page_chunks[0].copy()

        for previous, current in zip(
            page_chunks,
            page_chunks[1:]
        ):

            assert (
                previous[-CHUNK_OVERLAP:]
                == current[:CHUNK_OVERLAP]
            ), "Incorrect overlap"

            reconstructed.extend(
                current[CHUNK_OVERLAP:]
            )

        assert reconstructed == page["text"].split(), \
            "Text reconstruction failed"

    return True


# ==========================================
# 8. Export Dataset
# ==========================================

def save_chunks(chunks, output_path=CHUNKS_PATH):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(output_path, "r", encoding="utf-8") as file:

        saved_chunks = json.load(file)

    assert saved_chunks == chunks, \
        "JSON verification failed"

    return output_path


# ==========================================
# 9. Complete Preprocessing Pipeline
# ==========================================

def run_preprocessing(
    pdf_path=PDF_PATH,
    output_path=CHUNKS_PATH
):

    raw_pages = extract_pages(pdf_path)

    cleaned = clean_pages(raw_pages)

    chunks = generate_chunks(cleaned)

    validate_chunks(chunks, cleaned)

    saved_path = save_chunks(chunks, output_path)

    lengths = [
        len(chunk["text"].split())
        for chunk in chunks
    ]

    print("Preprocessing completed successfully!")
    print("Extracted pages:", len(raw_pages))
    print("Generated chunks:", len(chunks))
    print("Unique IDs:", len({
        chunk["chunk_id"] for chunk in chunks
    }))
    print("Minimum chunk length:", min(lengths))
    print("Maximum chunk length:", max(lengths))
    print("Average chunk length:",
          round(sum(lengths) / len(lengths), 2))
    print("All validation checks passed!")
    print("Saved to:", saved_path)

    return chunks


if __name__ == "__main__":

    run_preprocessing()