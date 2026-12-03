from pathlib import Path
import json
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent

PAPERS_DIR = BASE_DIR / "papers"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

PAPERS = {
    "attention_is_all_you_need": "attention_is_all_you_need.pdf",
    "moshi": "moshi.pdf",
    "dynamic_chunking": "dynamic_chunking.pdf"
}


def extract_pdf(paper_name, filename):

    pdf_path = PAPERS_DIR / filename

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "paper": paper_name,
                "page": page_number,
                "text": text.strip()
            })

    return documents


def main():

    all_documents = []

    for paper_name, filename in PAPERS.items():

        documents = extract_pdf(paper_name, filename)

        all_documents.extend(documents)

        print(f"\nPaper: {paper_name}")
        print(f"Pages extracted: {len(documents)}")

    output_file = OUTPUT_DIR / "extracted_papers.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            all_documents,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nExtraction completed!")
    print(f"Total pages extracted: {len(all_documents)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()