import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "results" / "results.csv"

COLUMNS = [
    "request_id",
    "scenario",
    "source",
    "start_time",
    "first_token_ms",
    "total_ms",
    "status",
    "retries",
    "tokens_in",
    "tokens_out",
    "retrieval_setting",
    "answer_grade",
]

VALID_STATUSES = {
    "ok",
    "rate_limited",
    "timeout",
    "error",
}

VALID_GRADES = {
    "",
    "correct",
    "wrong",
    "refused_correctly",
    "refused_wrongly",
}


def ensure_csv_ready():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
        return

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        existing_header = next(reader, None)

    if existing_header != COLUMNS:
        raise ValueError(
            "Existing results.csv has an unexpected header.\n"
            f"Expected: {COLUMNS}\n"
            f"Found: {existing_header}"
        )


def save_result(row):
    ensure_csv_ready()

    if row.get("status") not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {row.get('status')}")

    grade = row.get("answer_grade") or ""

    if grade not in VALID_GRADES:
        raise ValueError(f"Invalid answer grade: {grade}")

    clean_row = {
        column: row.get(column, "")
        for column in COLUMNS
    }

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writerow(clean_row)

    print(f"Result saved successfully: {CSV_PATH}")