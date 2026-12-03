
import json
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "results" / "chunks.json"
QUESTIONS_FILE = BASE_DIR / "results" / "evaluation_questions.json"

MAX_CANDIDATES = 5


def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("=" * 65)
    print("THE RELAY - UNIQUE GOLD PAGE CANDIDATES")
    print("=" * 65)

    for question in questions:
        print("\n" + "=" * 65)
        print(question["id"], "-", question["question"])
        print("=" * 65)

        if not question["expected_answerable"]:
            print("UNANSWERABLE - No gold pages required.")
            continue

        expected_paper = question["expected_paper"]
        terms = question["relevant_terms"]

        page_matches = defaultdict(list)

        for chunk in chunks:
            if chunk["paper"] != expected_paper:
                continue

            text = chunk["text"].lower()

            matched_terms = [
                term for term in terms
                if term.lower() in text
            ]

            if matched_terms:
                page_matches[chunk["page"]].append({
                    "chunk_id": chunk["chunk_id"],
                    "matched_terms": matched_terms,
                    "match_count": len(matched_terms),
                    "text": chunk["text"][:700]
                })

        ranked_pages = []

        for page, page_chunks in page_matches.items():
            best_chunk = max(
                page_chunks,
                key=lambda item: item["match_count"]
            )

            all_terms = sorted({
                term
                for item in page_chunks
                for term in item["matched_terms"]
            })

            ranked_pages.append({
                "page": page,
                "score": len(all_terms),
                "terms": all_terms,
                "best_chunk": best_chunk
            })

        ranked_pages.sort(
            key=lambda item: (-item["score"], item["page"])
        )

        if not ranked_pages:
            print("No candidate pages found.")
            continue

        for candidate in ranked_pages[:MAX_CANDIDATES]:
            print("\nCandidate page:", candidate["page"])
            print("Matched terms:", candidate["terms"])
            print("Chunk:", candidate["best_chunk"]["chunk_id"])
            print("Passage:", candidate["best_chunk"]["text"])
            print("-" * 50)

    print("\nInspection completed.")
    print("Candidates must still be verified against the original PDFs.")


if __name__ == "__main__":
    main()
