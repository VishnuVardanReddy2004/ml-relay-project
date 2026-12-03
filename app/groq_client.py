import os
import re
import json
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import Groq

from app.retrieval import RetrievalEngine
from app.logger import save_result


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

TOP_K = 8
EVIDENCE_THRESHOLD = 0.1238

# Keep this at 1 until the citation validation is checked.
MAX_QUESTIONS_PER_RUN = 1

RETRIEVAL_SETTING = "tfidf_top8_250word_chunks"

CHUNKS_PATH = BASE_DIR / "results" / "chunks.json"
QUESTIONS_PATH = BASE_DIR / "results" / "evaluation_questions.json"

RESULTS_DIR = BASE_DIR / "results"
METADATA_PATH = RESULTS_DIR / "request_metadata.jsonl"


# --------------------------------------------------
# GROQ CLIENT
# --------------------------------------------------

def get_client():

    if not API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return Groq(
        api_key=API_KEY,
        timeout=30.0,
        max_retries=0
    )


# --------------------------------------------------
# TOKEN USAGE HELPER
# --------------------------------------------------

def get_usage_value(usage, field):

    if usage is None:
        return None

    if isinstance(usage, dict):
        return usage.get(field)

    return getattr(usage, field, None)


# --------------------------------------------------
# ERROR CLASSIFICATION
# --------------------------------------------------

def classify_error(error):

    status_code = getattr(error, "status_code", None)
    error_name = type(error).__name__.lower()
    error_message = str(error).lower()

    if status_code == 429 or "rate_limit" in error_name:
        return "rate_limited"

    if (
        "timeout" in error_name
        or "timed out" in error_message
    ):
        return "timeout"

    return "error"


# --------------------------------------------------
# CITATION VALIDATION
# --------------------------------------------------

def normalize_paper_name(name):

    """
    Normalize paper names for comparison.

    Example:
    attention_is_all_you_need
    Attention Is All You Need
    """

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def validate_citations(answer, passages):

    """
    Check whether every citation in the answer refers
    to a paper/page pair present in the retrieved passages.

    This checks citation support by retrieval presence.
    It does not prove that the cited passage supports
    the factual claim itself.
    """

    retrieved_pairs = set()

    for passage in passages:

        paper = passage.get("paper")
        page = passage.get("page")

        if paper is not None and page is not None:

            retrieved_pairs.add(
                (
                    normalize_paper_name(paper),
                    str(page).strip()
                )
            )

    citation_pattern = re.compile(
        r"\[([^,\]]+),\s*p\.?\s*(\d+)\]",
        re.IGNORECASE
    )

    citations = citation_pattern.findall(answer)

    valid_citations = []
    invalid_citations = []

    for paper, page in citations:

        citation = {
            "paper": paper.strip(),
            "page": page.strip()
        }

        pair = (
            normalize_paper_name(paper),
            str(page).strip()
        )

        if pair in retrieved_pairs:
            valid_citations.append(citation)
        else:
            invalid_citations.append(citation)

    return {
        "citation_count": len(citations),
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "all_citations_valid": (
            len(citations) > 0
            and len(invalid_citations) == 0
        ),
        "has_citations": len(citations) > 0
    }


def is_citation_compliant(citation_check):
    """
    Check citation presence and retrieval matching.

    This does not establish semantic support.
    """
    return (
        citation_check is not None
        and citation_check.get("all_citations_valid", False)
    )


# --------------------------------------------------
# SAVE REQUEST METADATA
# --------------------------------------------------

def save_request_metadata(metadata):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        METADATA_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(metadata, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# GENERATE STREAMING ANSWER
# --------------------------------------------------

def generate_answer(client, question, passages):

    # Do not spend a model request when retrieval
    # returned no evidence.
    if not passages:

        refusal_start = time.perf_counter()

        return {
            "answer": (
                "The supplied research passages do not contain "
                "enough information to answer this question."
            ),
            "ttft_ms": None,
            "total_ms": (
                time.perf_counter() - refusal_start
            ) * 1000,
            "tokens_in": 0,
            "tokens_out": 0,
            "finish_reason": None,
            "error": None,
            "error_type": None,
            "status": "ok",
            "response_headers": {}
        }

    context_parts = []

    for index, passage in enumerate(passages, start=1):

        context_parts.append(
            f"""
Passage {index}
Paper: {passage.get('paper', 'Unknown')}
Page: {passage.get('page', 'Unknown')}
Text: {passage.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    allowed_citations = sorted({
        (
            str(passage.get("paper", "Unknown")),
            str(passage.get("page", "Unknown"))
        )
        for passage in passages
    })

    allowed_citation_text = "\n".join(
        f"[{paper}, p. {page}]"
        for paper, page in allowed_citations
    )

    system_prompt = """
You are a research assistant for a research-paper question-answering system.

Answer questions using ONLY the supplied research paper passages.

Rules:
1. Never invent information.
2. Explain concepts in simple language.
3. Cite every important factual claim.
4. Use citations in this format: [paper_name, p. page_number]
5. Use only exact paper names and page numbers listed in ALLOWED CITATIONS.
6. Never cite a page that is not listed there.
7. Never create fake citations.
8. If evidence is insufficient, clearly say:
   "The supplied research passages do not contain enough information to answer this question."
9. Do not use outside knowledge.
10. Give a clear and concise conclusion.
11. Do not guess missing page numbers or paper names.
"""

    user_prompt = f"""
Question:
{question}

ALLOWED CITATIONS:
{allowed_citation_text}

Research paper passages:
{context}

Answer using only the supplied passages.
Use only the exact citations listed in ALLOWED CITATIONS.
"""

    answer = ""
    first_token_time = None
    start_time = time.perf_counter()

    finish_reason = None
    tokens_in = None
    tokens_out = None

    error_message = None
    error_type = None
    status = "ok"

    response_headers = {}
    stream = None

    try:

        raw_response = client.chat.completions.with_raw_response.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_completion_tokens=1600,
            stream=True
        )

        # Save rate-limit and request headers only.
        for name, value in raw_response.headers.items():

            key = name.lower()

            if (
                key.startswith("x-ratelimit-")
                or key in ("retry-after", "x-request-id", "date")
            ):
                response_headers[key] = value

        stream = raw_response.parse()

        print("\nGroq Answer:\n")
        print("-" * 60)

        for chunk in stream:

            usage = getattr(chunk, "usage", None)

            if usage is None:
                x_groq = getattr(chunk, "x_groq", None)
                usage = getattr(x_groq, "usage", None)

            if usage is not None:
                tokens_in = get_usage_value(
                    usage, "prompt_tokens"
                )

                tokens_out = get_usage_value(
                    usage, "completion_tokens"
                )

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            content = choice.delta.content

            if content:

                if first_token_time is None:
                    first_token_time = time.perf_counter()

                answer += content
                print(content, end="", flush=True)

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        print("\n" + "-" * 60)

    except Exception as error:

        error_message = str(error)
        error_type = type(error).__name__
        status = classify_error(error)

        # Capture headers from HTTP errors such as 429, if available.
        error_response = getattr(error, "response", None)

        if error_response is not None:

            for name, value in error_response.headers.items():

                key = name.lower()

                if (
                    key.startswith("x-ratelimit-")
                    or key in ("retry-after", "x-request-id", "date")
                ):
                    response_headers[key] = value

    finally:

        if stream is not None:

            try:
                stream.close()
            except Exception:
                pass

    end_time = time.perf_counter()

    total_ms = (end_time - start_time) * 1000

    ttft_ms = None

    if first_token_time is not None:
        ttft_ms = (first_token_time - start_time) * 1000

    return {
        "answer": answer,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "finish_reason": finish_reason,
        "error": error_message,
        "error_type": error_type,
        "status": status,
        "response_headers": response_headers
    }


# --------------------------------------------------
# LOAD EVALUATION QUESTIONS
# --------------------------------------------------

def load_questions():

    if not QUESTIONS_PATH.exists():

        raise FileNotFoundError(
            f"Evaluation questions not found: {QUESTIONS_PATH}"
        )

    with open(
        QUESTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    questions = dataset.get("questions", [])

    if not questions:

        raise ValueError(
            "No evaluation questions found."
        )

    return questions


# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

def load_chunks():

    if not CHUNKS_PATH.exists():

        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_PATH}"
        )

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        raise ValueError(
            "No chunks found in chunks.json."
        )

    return chunks


# --------------------------------------------------
# SAVE REQUEST METRICS
# --------------------------------------------------

def save_request_metrics(
    request_id,
    start_time,
    metrics,
    status
):

    result = {
        "request_id": request_id,
        "scenario": "baseline",
        "source": "real",
        "start_time": start_time,

        "first_token_ms": (
            round(metrics["ttft_ms"], 2)
            if metrics["ttft_ms"] is not None
            else ""
        ),

        "total_ms": round(
            metrics["total_ms"],
            2
        ),

        "status": status,
        "retries": 0,

        "tokens_in": (
            metrics["tokens_in"]
            if metrics["tokens_in"] is not None
            else ""
        ),

        "tokens_out": (
            metrics["tokens_out"]
            if metrics["tokens_out"] is not None
            else ""
        ),

        "retrieval_setting": RETRIEVAL_SETTING,
        "answer_grade": ""
    }

    save_result(result)


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    print("=" * 60)
    print("THE RELAY - GROQ RAG PIPELINE")
    print("=" * 60)

    print(f"Model: {MODEL}")
    print(f"Retrieval configuration: {RETRIEVAL_SETTING}")
    print(f"Top K: {TOP_K}")
    print(f"Requests in this run: {MAX_QUESTIONS_PER_RUN}")

    chunks = load_chunks()
    questions = load_questions()

    print(f"\nTotal chunks loaded: {len(chunks)}")
    print(f"Total evaluation questions: {len(questions)}")

    selected_questions = questions[-MAX_QUESTIONS_PER_RUN:]

    retrieval_engine = RetrievalEngine(chunks)
    client = get_client()

    successful_requests = 0
    failed_requests = 0

    for question_data in selected_questions:

        question_id = question_data["id"]
        question = question_data["question"]

        request_id = str(uuid.uuid4())

        request_start = datetime.now(
            timezone.utc
        ).isoformat()

        request_timer = time.perf_counter()

        print("\n" + "=" * 60)
        print(f"Question ID: {question_id}")
        print(f"Question: {question}")
        print("=" * 60)

        metrics = {
            "answer": "",
            "ttft_ms": None,
            "total_ms": 0,
            "tokens_in": None,
            "tokens_out": None,
            "finish_reason": None,
            "error": None,
            "error_type": None,
            "status": "error"
        }

        status = "error"
        passages = []
        citation_check = None

        try:

            print("\nRetrieving research passages...")

            passages = retrieval_engine.search(
                question,
                top_k=TOP_K
            )

            print(
                f"Retrieved passages: {len(passages)}"
            )

            for passage in passages:

                print(
                    f"- {passage.get('paper', 'Unknown')}, "
                    f"page {passage.get('page', 'Unknown')}, "
                    f"score {passage.get('score', 0)}"
                )

            evidence_check = retrieval_engine.evaluate_evidence(
                passages,
                min_score=EVIDENCE_THRESHOLD
            )

            print("\nEVIDENCE GATE")
            print("-" * 60)
            print(f"Highest score: {evidence_check['highest_score']:.4f}")
            print(f"Threshold: {EVIDENCE_THRESHOLD:.4f}")
            print(f"Decision: {evidence_check['reason']}")

            answer_passages = (
                passages if evidence_check["has_evidence"] else []
            )

            if answer_passages:
                print("\nEvidence passed. Sending request to Groq...")
            else:
                print("\nEvidence insufficient. Skipping Groq API call.")

            metrics = generate_answer(
                client,
                question,
                answer_passages
            )

            status = metrics["status"]

            if status == "ok" and metrics["answer"].strip():

                citation_check = validate_citations(
                    metrics["answer"],
                    passages
                )

                print("\nCITATION VALIDATION")
                print("-" * 60)

                print(
                    "Citations found: "
                    f"{citation_check['citation_count']}"
                )

                print(
                    "Valid citations: "
                    f"{len(citation_check['valid_citations'])}"
                )

                print(
                    "Invalid citations: "
                    f"{len(citation_check['invalid_citations'])}"
                )

                if citation_check["invalid_citations"]:

                    print(
                        "\nWARNING: The answer contains citations "
                        "that were not present in the retrieved passages."
                    )

                    for citation in citation_check["invalid_citations"]:

                        print(
                            f"- [{citation['paper']}, "
                            f"p. {citation['page']}]"
                        )

                elif not citation_check["has_citations"]:

                    print(
                        "WARNING: No citations were found in the answer."
                    )

                else:

                    print(
                        "All detected citations match retrieved passages."
                    )

                # Do not count answers with missing or invalid
                # citations as successful requests.
                if not is_citation_compliant(citation_check):

                    status = "error"

                    metrics["error"] = (
                        "Citation compliance failed: "
                        "the answer contains missing or invalid citations."
                    )

                    print(
                        "\nWARNING: Request marked as failed "
                        "because citation compliance was not satisfied."
                    )

            elif status == "ok":

                status = "error"

                metrics["error"] = (
                    "The model returned an empty answer."
                )

        except Exception as error:

            status = classify_error(error)

            metrics["error"] = str(error)
            metrics["error_type"] = type(error).__name__

            print("\nPipeline request failed.")

            print(
                f"Error type: {type(error).__name__}"
            )

            print(f"Error message: {error}")

        finally:

            # Preserve elapsed time even if retrieval or another
            # pipeline step fails before the model call.
            if metrics["total_ms"] == 0:

                metrics["total_ms"] = (
                    time.perf_counter() - request_timer
                ) * 1000

        # Save the assignment-required CSV row.
        save_request_metrics(
            request_id,
            request_start,
            metrics,
            status
        )

        # Save additional details separately so the required
        # results.csv column structure remains unchanged.
        metadata = {
            "request_id": request_id,
            "question_id": question_id,
            "question": question,
            "model": MODEL,
            "retrieval_setting": RETRIEVAL_SETTING,

            "retrieved_passages": [
                {
                    "paper": passage.get("paper"),
                    "page": passage.get("page"),
                    "score": passage.get("score")
                }
                for passage in passages
            ],

            "answer": metrics["answer"],
            "citation_validation": citation_check,
            "status": status,
            "error": metrics["error"],
            "error_type": metrics["error_type"],
            "finish_reason": metrics["finish_reason"],
            "rate_limit_headers": metrics.get("response_headers", {})
        }

        save_request_metadata(metadata)

        if status == "ok":
            successful_requests += 1
        else:
            failed_requests += 1

        print("\n--- ONE REQUEST DIAGNOSTICS ---")
        print("Status:", metrics["status"])
        print("Answer length:", len(metrics["answer"]))
        print("Finish reason:", metrics["finish_reason"])
        print("Input tokens:", metrics["tokens_in"])
        print("Output tokens:", metrics["tokens_out"])
        print("First token latency:", metrics["ttft_ms"])
        print("Total latency:", metrics["total_ms"])
        print("Error:", metrics["error"])

        if metrics["error"]:

            print(
                f"Error: {metrics['error']}"
            )

        if metrics["finish_reason"] == "length":

            print(
                "Warning: Response reached the "
                "completion token limit."
            )

        print(
            f"\nResult saved for {question_id}."
        )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED")
    print("=" * 60)

    print(
        f"Requests attempted: {len(selected_questions)}"
    )

    print(
        f"Successful requests: {successful_requests}"
    )

    print(
        f"Failed requests: {failed_requests}"
    )

    print(
        "\nCSV output: "
        f"{BASE_DIR / 'results' / 'results.csv'}"
    )

    print(
        "Metadata output: "
        f"{METADATA_PATH}"
    )

    print("=" * 60)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nPipeline could not start.")

        print(
            f"Error type: {type(error).__name__}"
        )

        print(
            f"Error message: {error}"
        )