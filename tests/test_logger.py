import csv
import pytest

import app.logger as logger


@pytest.fixture
def temporary_csv(tmp_path, monkeypatch):
    test_file = tmp_path / "test_results.csv"
    monkeypatch.setattr(logger, "CSV_PATH", test_file)
    return test_file


def test_csv_header_creation(temporary_csv):
    logger.ensure_csv_ready()

    with open(temporary_csv, newline="", encoding="utf-8") as file:
        header = next(csv.reader(file))

    assert header == logger.COLUMNS
    assert len(header) == 12


def test_save_valid_result(temporary_csv):
    row = {
        "request_id": "test-001",
        "scenario": "baseline",
        "source": "real",
        "start_time": "2026-11-11T10:00:00+00:00",
        "first_token_ms": 100,
        "total_ms": 200,
        "status": "ok",
        "retries": 0,
        "tokens_in": 100,
        "tokens_out": 50,
        "retrieval_setting": "tfidf_top8",
        "answer_grade": "correct"
    }

    logger.save_result(row)

    with open(temporary_csv, newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    assert len(records) == 1
    assert records[0]["request_id"] == "test-001"
    assert records[0]["answer_grade"] == "correct"


def test_append_multiple_results(temporary_csv):
    logger.save_result({"request_id": "one", "status": "ok"})
    logger.save_result({"request_id": "two", "status": "timeout"})

    with open(temporary_csv, newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    assert len(records) == 2


def test_invalid_status_rejected(temporary_csv):
    with pytest.raises(ValueError):
        logger.save_result({"status": "invalid"})


def test_invalid_grade_rejected(temporary_csv):
    with pytest.raises(ValueError):
        logger.save_result({
            "status": "ok",
            "answer_grade": "maybe"
        })


def test_unmeasured_fields_remain_blank(temporary_csv):
    logger.save_result({
        "request_id": "test-blank",
        "status": "rate_limited"
    })

    with open(temporary_csv, newline="", encoding="utf-8") as file:
        record = list(csv.DictReader(file))[0]

    assert record["first_token_ms"] == ""
    assert record["tokens_in"] == ""
    assert record["tokens_out"] == ""


def test_wrong_existing_header_rejected(temporary_csv):
    temporary_csv.write_text(
        "wrong,header\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        logger.ensure_csv_ready()
