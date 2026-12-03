
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results" / "extracted_papers.json"
OUTPUT_FILE = BASE_DIR / "results" / "chunks.json"


def create_chunks(documents, chunk_size=250, overlap=50):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    all_chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0
        chunk_number = 1

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            all_chunks.append({
                "chunk_id": (
                    f'{document["paper"]}_'
                    f'{document["page"]}_'
                    f'{chunk_number}'
                ),
                "paper": document["paper"],
                "page": document["page"],
                "text": chunk_text,
                "word_count": len(words[start:end])
            })

            if end == len(words):
                break

            start = end - overlap
            chunk_number += 1

    return all_chunks


def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    chunks = create_chunks(documents)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    print("Chunking completed!")
    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Chunk size: 250 words")
    print(f"Overlap: 50 words")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
