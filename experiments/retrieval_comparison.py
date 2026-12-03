import json
import csv
import time
import statistics

from pathlib import Path
from datetime import datetime, timezone

from app.retrieval import RetrievalEngine


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "results" / "chunks.json"
QUESTIONS_FILE = BASE_DIR / "results" / "evaluation_questions.json"
OUTPUT_FILE = BASE_DIR / "results" / "retrieval_comparison.csv"

REPEATS = 30

# Four retrieval methods and four retrieval settings each.
# Two-stage retrieval first selects candidate_k passages with TF-IDF,
# then reranks those candidates semantically.
CONFIGURATIONS = []

for method in ["tfidf", "semantic", "hybrid", "two_stage"]:

    CONFIGURATIONS.extend([
        {
            "name": f"{method}_top3",
            "method": method,
            "top_k": 3,
            "unique_pages": False,
            "candidate_k": 20 if method == "two_stage" else ""
        },
        {
            "name": f"{method}_top5",
            "method": method,
            "top_k": 5,
            "unique_pages": False,
            "candidate_k": 20 if method == "two_stage" else ""
        },
        {
            "name": f"{method}_top5_unique_pages",
            "method": method,
            "top_k": 5,
            "unique_pages": True,
            "candidate_k": 20 if method == "two_stage" else ""
        },
        {
            "name": f"{method}_top8",
            "method": method,
            "top_k": 8,
            "unique_pages": False,
            "candidate_k": 20 if method == "two_stage" else ""
        }
    ])


def percentile(values, percent):

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percent / 100

    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def load_json(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_chunks():
    return load_json(CHUNKS_FILE)


def load_questions():

    dataset = load_json(QUESTIONS_FILE)

    questions = dataset.get("questions", [])

    if not questions:
        raise ValueError(
            "No questions found in evaluation_questions.json"
        )

    return questions, dataset.get("page_labels_verified", False)


def evaluate_retrieval(results, question):

    expected_answerable = question["expected_answerable"]
    expected_paper = question.get("expected_paper")
    gold_pages = set(question.get("gold_pages", []))

    retrieved_pages = {
        result["page"]
        for result in results
        if result.get("paper") == expected_paper
    } if expected_paper else set()

    retrieved_papers = {
        result["paper"]
        for result in results
    }

    gold_page_hits = retrieved_pages.intersection(gold_pages)

    if gold_pages:
        gold_page_recall = (
            len(gold_page_hits) / len(gold_pages)
        )
    else:
        gold_page_recall = None

    expected_paper_hit = (
        expected_paper in retrieved_papers
        if expected_paper
        else False
    )

    # Retrieval alone does not constitute an answer refusal.
    unanswerable_nonempty = (
        not expected_answerable and len(results) > 0
    )

    return {
        "expected_answerable": expected_answerable,
        "expected_paper": expected_paper or "",

        "gold_pages": ";".join(
            str(page) for page in sorted(gold_pages)
        ),

        "retrieved_pages": ";".join(
            str(page) for page in sorted(retrieved_pages)
        ),

        "gold_page_hits": ";".join(
            str(page) for page in sorted(gold_page_hits)
        ),

        "gold_page_hit_count": len(gold_page_hits),
        "gold_page_count": len(gold_pages),

        "gold_page_recall": (
            round(gold_page_recall, 4)
            if gold_page_recall is not None
            else ""
        ),

        "expected_paper_hit": expected_paper_hit,
        "relevant_retrieved_count": len(gold_page_hits),
        "unanswerable_nonempty": unanswerable_nonempty
    }


def measure_query(engine, question, config):

    question_text = question["question"]
    method = config["method"]

    # Pass candidate_k only to the two-stage method.
    search_kwargs = {
        "top_k": config["top_k"],
        "unique_pages": config["unique_pages"],
        "method": method
    }

    if method == "two_stage":
        search_kwargs["candidate_k"] = config["candidate_k"]

    # Warm-up excluded from timing measurements.
    engine.search(question_text, **search_kwargs)

    timings = []
    results = None

    for _ in range(REPEATS):

        start = time.perf_counter_ns()

        results = engine.search(question_text, **search_kwargs)

        end = time.perf_counter_ns()

        elapsed_ms = (end - start) / 1_000_000
        timings.append(elapsed_ms)

    diagnostics = engine.get_diagnostics(results)
    quality = evaluate_retrieval(results, question)

    return {
        "results": results,
        "p50_ms": round(statistics.median(timings), 4),
        "p95_ms": round(percentile(timings, 95), 4),
        "average_score": diagnostics["average_score"],
        "highest_score": diagnostics["highest_score"],
        "retrieved_count": diagnostics["retrieved_count"],
        "papers_found": ";".join(diagnostics["papers_found"]),
        **quality
    }


def run_experiments(engine, questions):

    rows = []

    for config in CONFIGURATIONS:

        print("\n" + "=" * 70)
        print("Configuration:", config["name"])
        print("Method:", config["method"])
        print("Top K:", config["top_k"])
        print("Unique pages:", config["unique_pages"])

        if config["method"] == "two_stage":
            print("TF-IDF candidate K:", config["candidate_k"])

        print("=" * 70)

        for question in questions:

            metrics = measure_query(
                engine,
                question,
                config
            )

            row = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "configuration": config["name"],
                "method": config["method"],
                "question_id": question["id"],
                "question": question["question"],

                "top_k": config["top_k"],
                "unique_pages": config["unique_pages"],
                "candidate_k": config["candidate_k"],

                "expected_answerable": metrics[
                    "expected_answerable"
                ],

                "expected_paper": metrics["expected_paper"],
                "gold_pages": metrics["gold_pages"],
                "retrieved_pages": metrics["retrieved_pages"],
                "gold_page_hits": metrics["gold_page_hits"],

                "gold_page_hit_count": metrics[
                    "gold_page_hit_count"
                ],

                "gold_page_count": metrics["gold_page_count"],
                "gold_page_recall": metrics["gold_page_recall"],

                "expected_paper_hit": metrics[
                    "expected_paper_hit"
                ],

                "relevant_retrieved_count": metrics[
                    "relevant_retrieved_count"
                ],

                "unanswerable_nonempty": metrics[
                    "unanswerable_nonempty"
                ],

                "retrieved_count": metrics["retrieved_count"],
                "average_score": metrics["average_score"],
                "highest_score": metrics["highest_score"],

                "retrieval_time_p50_ms": metrics["p50_ms"],
                "retrieval_time_p95_ms": metrics["p95_ms"],

                "timing_repeats": REPEATS,
                "papers_found": metrics["papers_found"],

                # Filled in by threshold evaluation.
                "selected_evidence_threshold": "",
                "evidence_passed": "",
                "evidence_decision": ""
            }

            rows.append(row)

            print(
                f"\n{question['id']}: {question['question']}"
                f"\nMethod: {config['method']}"
                f"\nAnswerable: {metrics['expected_answerable']}"
                f"\nRetrieved: {metrics['retrieved_count']}"
                f"\nExpected paper found: "
                f"{metrics['expected_paper_hit']}"
                f"\nGold pages: "
                f"{metrics['gold_pages'] or 'None'}"
                f"\nRetrieved gold pages: "
                f"{metrics['gold_page_hits'] or 'None'}"
                f"\nGold-page recall: "
                f"{metrics['gold_page_recall'] if metrics['gold_page_recall'] != '' else 'N/A'}"
                f"\nHighest score: {metrics['highest_score']}"
                f"\nRetrieval p50: {metrics['p50_ms']} ms"
                f"\nRetrieval p95: {metrics['p95_ms']} ms"
            )

    return rows


def generate_threshold_candidates(config_rows):

    scores = sorted({
        float(row["highest_score"])
        for row in config_rows
    })

    if not scores:
        return [0.0]

    candidates = {0.0}

    # Test observed scores and midpoints between scores.
    for score in scores:
        candidates.add(score)

    for index in range(len(scores) - 1):

        midpoint = (
            scores[index] + scores[index + 1]
        ) / 2

        candidates.add(midpoint)

    # Include a threshold that rejects every question.
    candidates.add(scores[-1] + 0.000001)

    return sorted(candidates)


def evaluate_thresholds(rows):

    print("\n" + "=" * 70)
    print("EVIDENCE THRESHOLD EVALUATION")
    print("=" * 70)

    for config in CONFIGURATIONS:

        config_rows = [
            row for row in rows
            if row["configuration"] == config["name"]
        ]

        candidates = generate_threshold_candidates(
            config_rows
        )

        best_threshold = None
        best_balanced_accuracy = -1
        best_metrics = None

        for threshold in candidates:

            true_positive = 0
            false_negative = 0
            true_negative = 0
            false_positive = 0

            for row in config_rows:

                expected = bool(row["expected_answerable"])

                decision = (
                    float(row["highest_score"]) >= threshold
                )

                if expected and decision:
                    true_positive += 1

                elif expected and not decision:
                    false_negative += 1

                elif not expected and not decision:
                    true_negative += 1

                else:
                    false_positive += 1

            sensitivity = (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative
                else 0
            )

            specificity = (
                true_negative / (true_negative + false_positive)
                if true_negative + false_positive
                else 0
            )

            balanced_accuracy = (
                sensitivity + specificity
            ) / 2

            if balanced_accuracy > best_balanced_accuracy:
                best_balanced_accuracy = balanced_accuracy
                best_threshold = threshold

                best_metrics = {
                    "true_positive": true_positive,
                    "false_negative": false_negative,
                    "true_negative": true_negative,
                    "false_positive": false_positive,
                    "sensitivity": sensitivity,
                    "specificity": specificity,
                    "balanced_accuracy": balanced_accuracy
                }

            elif (
                balanced_accuracy == best_balanced_accuracy
                and threshold > best_threshold
            ):
                # On a tie, prefer the more conservative threshold.
                best_threshold = threshold

                best_metrics = {
                    "true_positive": true_positive,
                    "false_negative": false_negative,
                    "true_negative": true_negative,
                    "false_positive": false_positive,
                    "sensitivity": sensitivity,
                    "specificity": specificity,
                    "balanced_accuracy": balanced_accuracy
                }

        # Apply the exploratory threshold to each recorded query.
        for row in config_rows:

            decision = (
                float(row["highest_score"]) >= best_threshold
            )

            row["selected_evidence_threshold"] = round(
                best_threshold, 6
            )

            row["evidence_passed"] = decision

            row["evidence_decision"] = (
                "evidence_available"
                if decision
                else "abstain_insufficient_score"
            )

        print(f"\nConfiguration: {config['name']}")
        print("Selected exploratory threshold:", round(best_threshold, 6))

        print(
            "True positives:",
            best_metrics["true_positive"]
        )

        print(
            "False negatives:",
            best_metrics["false_negative"]
        )

        print(
            "True negatives:",
            best_metrics["true_negative"]
        )

        print(
            "False positives:",
            best_metrics["false_positive"]
        )

        print(
            "Sensitivity:",
            round(best_metrics["sensitivity"], 4)
        )

        print(
            "Specificity:",
            round(best_metrics["specificity"], 4)
        )

        print(
            "Balanced accuracy:",
            round(best_metrics["balanced_accuracy"], 4)
        )

    print(
        "\nWARNING: Thresholds are selected and evaluated "
        "on the same small question set."
    )

    print(
        "Treat these results as exploratory, not as "
        "independent validation."
    )


def save_results(rows):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = [
        "timestamp",
        "configuration",
        "method",
        "question_id",
        "question",
        "top_k",
        "unique_pages",
        "candidate_k",
        "expected_answerable",
        "expected_paper",
        "gold_pages",
        "retrieved_pages",
        "gold_page_hits",
        "gold_page_hit_count",
        "gold_page_count",
        "gold_page_recall",
        "expected_paper_hit",
        "relevant_retrieved_count",
        "unanswerable_nonempty",
        "retrieved_count",
        "average_score",
        "highest_score",
        "retrieval_time_p50_ms",
        "retrieval_time_p95_ms",
        "timing_repeats",
        "papers_found",
        "selected_evidence_threshold",
        "evidence_passed",
        "evidence_decision"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nResults saved:", OUTPUT_FILE)


def print_summary(rows):

    print("\n" + "=" * 70)
    print("RETRIEVAL QUALITY SUMMARY")
    print("=" * 70)

    for config in CONFIGURATIONS:

        config_rows = [
            row for row in rows
            if row["configuration"] == config["name"]
        ]

        answerable_rows = [
            row for row in config_rows
            if row["expected_answerable"]
        ]

        unanswerable_rows = [
            row for row in config_rows
            if not row["expected_answerable"]
        ]

        paper_hits = sum(
            row["expected_paper_hit"]
            for row in answerable_rows
        )

        valid_recall_rows = [
            row for row in answerable_rows
            if row["gold_page_recall"] != ""
        ]

        average_recall = (
            statistics.mean(
                row["gold_page_recall"]
                for row in valid_recall_rows
            )
            if valid_recall_rows
            else None
        )

        nonempty_unanswerable = sum(
            row["unanswerable_nonempty"]
            for row in unanswerable_rows
        )

        average_p50 = (
            statistics.mean(
                row["retrieval_time_p50_ms"]
                for row in config_rows
            )
            if config_rows
            else None
        )

        average_p95 = (
            statistics.mean(
                row["retrieval_time_p95_ms"]
                for row in config_rows
            )
            if config_rows
            else None
        )

        correctly_passed = sum(
            bool(row["evidence_passed"])
            for row in answerable_rows
        )

        correctly_rejected = sum(
            not bool(row["evidence_passed"])
            for row in unanswerable_rows
        )

        print(f"\nConfiguration: {config['name']}")

        print(
            f"Expected-paper hits: "
            f"{paper_hits}/{len(answerable_rows)}"
        )

        print(
            "Average gold-page recall:",
            round(average_recall, 4)
            if average_recall is not None
            else "Not measured"
        )

        print(
            "Average query retrieval p50:",
            round(average_p50, 4)
            if average_p50 is not None
            else "Not measured",
            "ms"
        )

        print(
            "Average query retrieval p95:",
            round(average_p95, 4)
            if average_p95 is not None
            else "Not measured",
            "ms"
        )

        print(
            f"Unanswerable questions with retrieved passages: "
            f"{nonempty_unanswerable}/{len(unanswerable_rows)}"
        )

        print(
            "Answerable questions passing evidence gate:",
            f"{correctly_passed}/{len(answerable_rows)}"
        )

        print(
            "Unanswerable questions rejected by evidence gate:",
            f"{correctly_rejected}/{len(unanswerable_rows)}"
        )

        print(
            "Note: Evidence-gate decisions use an exploratory "
            "threshold selected on this same dataset."
        )


def main():

    print("=" * 70)
    print("THE RELAY - RETRIEVAL PERFORMANCE AND QUALITY EXPERIMENT")
    print("=" * 70)

    chunks = load_chunks()
    questions, labels_verified = load_questions()

    print("\nTotal chunks:", len(chunks))
    print("Questions:", len(questions))
    print("Configurations:", len(CONFIGURATIONS))
    print("Timing repetitions:", REPEATS)
    print("Gold page labels verified:", labels_verified)

    if not labels_verified:
        print(
            "\nWARNING: Gold page labels are provisional. "
            "Verify them against the original PDFs before "
            "claiming final retrieval quality."
        )

    # Initialize the engine once.
    engine = RetrievalEngine(chunks)

    rows = run_experiments(engine, questions)

    # Compare evidence thresholds after collecting all scores.
    evaluate_thresholds(rows)

    save_results(rows)

    print_summary(rows)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print("Total experiment records:", len(rows))
    print(
        "Total retrieval timing runs:",
        len(rows) * REPEATS
    )

    print("Groq API calls: 0")
    print("Embedding model:", "all-MiniLM-L6-v2")

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()