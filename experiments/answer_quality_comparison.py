
import csv
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

from app.groq_client import (
    get_client,
    generate_answer,
    validate_citations,
    MODEL,
)
from app.retrieval import RetrievalEngine


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = BASE_DIR / "results" / "chunks.json"
QUESTIONS_PATH = BASE_DIR / "results" / "evaluation_questions.json"

CSV_PATH = BASE_DIR / "results" / "answer_quality_pilot.csv"
JSONL_PATH = BASE_DIR / "results" / "answer_quality_pilot.jsonl"

PILOT_QUESTION_IDS = ["Q09", "Q10"]
RETRIEVAL_SETTINGS = [3, 5, 8]


def main():

    print("Loading evaluation questions and chunks...")

    with open(CHUNKS_PATH, encoding="utf-8") as file:
        chunks = json.load(file)

    with open(QUESTIONS_PATH, encoding="utf-8") as file:
        all_questions = json.load(file)["questions"]

    questions = [
        q for q in all_questions
        if q["id"] in PILOT_QUESTION_IDS
    ]

    if len(questions) != len(PILOT_QUESTION_IDS):
        raise ValueError("One or more pilot questions are missing.")

    print("Initializing retrieval engine...")
    retrieval = RetrievalEngine(chunks)

    print("Initializing Groq client...")
    client = get_client()

    if client is None:
        raise RuntimeError("Groq client could not be initialized.")

    csv_fields = [
        "request_id",
        "timestamp",
        "model",
        "question_id",
        "question",
        "expected_answerable",
        "retrieval_setting",
        "top_k",
        "retrieved_passages",
        "answer",
        "citation_count",
        "valid_citations",
        "invalid_citations",
        "all_citations_valid",
        "ttft_ms",
        "total_ms",
        "tokens_in",
        "tokens_out",
        "status",
        "error",
        "answer_grade",
        "grader_notes",
    ]

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting answer-quality pilot.")
    print("Maximum planned Groq requests:", len(questions) * len(RETRIEVAL_SETTINGS))

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file, \
         open(JSONL_PATH, "w", encoding="utf-8") as jsonl_file:

        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        for question in questions:

            for top_k in RETRIEVAL_SETTINGS:

                request_id = str(uuid.uuid4())
                setting = f"tfidf_top{top_k}_250word_chunks"

                print("\n" + "=" * 60)
                print("Question:", question["id"])
                print("Setting:", setting)

                passages = retrieval.search(
                    question["question"],
                    top_k=top_k,
                    method="tfidf",
                    unique_pages=False,
                )

                print("Retrieved passages:", len(passages))

                metrics = generate_answer(
                    client,
                    question["question"],
                    passages,
                )

                answer = metrics["answer"]

                citation_result = validate_citations(
                    answer,
                    passages,
                )

                timestamp = datetime.now(timezone.utc).isoformat()

                row = {
                    "request_id": request_id,
                    "timestamp": timestamp,
                    "model": MODEL,
                    "question_id": question["id"],
                    "question": question["question"],
                    "expected_answerable": question["expected_answerable"],
                    "retrieval_setting": setting,
                    "top_k": top_k,
                    "retrieved_passages": json.dumps(
                        passages, ensure_ascii=False
                    ),
                    "answer": answer,
                    "citation_count": citation_result["citation_count"],
                    "valid_citations": json.dumps(
                        citation_result["valid_citations"],
                        ensure_ascii=False,
                    ),
                    "invalid_citations": json.dumps(
                        citation_result["invalid_citations"],
                        ensure_ascii=False,
                    ),
                    "all_citations_valid": citation_result["all_citations_valid"],
                    "ttft_ms": metrics["ttft_ms"],
                    "total_ms": metrics["total_ms"],
                    "tokens_in": metrics["tokens_in"],
                    "tokens_out": metrics["tokens_out"],
                    "status": metrics["status"],
                    "error": metrics["error"],
                    "answer_grade": "",
                    "grader_notes": "",
                }

                writer.writerow(row)
                csv_file.flush()

                jsonl_file.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )
                jsonl_file.flush()

                print("Status:", metrics["status"])
                print("TTFT:", metrics["ttft_ms"])
                print("Total time:", metrics["total_ms"])
                print("Input tokens:", metrics["tokens_in"])
                print("Output tokens:", metrics["tokens_out"])
                print("Citation check:", citation_result["all_citations_valid"])
                if metrics["status"] == "rate_limited":
                    print("Rate limit reached. Stopping pilot to protect quota.")
                    return

    print("\nPILOT COMPLETED")
    print("CSV:", CSV_PATH)
    print("JSONL:", JSONL_PATH)


if __name__ == "__main__":
    main()
