import json
import os
import time
from io import BytesIO

from fastapi.testclient import TestClient
from openpyxl import Workbook

from apps.api.main import MAX_UPLOAD_BYTES, _remove_expired_uploads, create_app
from core.agents import Figure
from core.service import AnalysisLedgerEntry, AnalysisResult


def _result():
    return AnalysisResult(
        reply_type="answer",
        figures=[Figure(label="Rows", value=2, unit="rows")],
        ledger_entries=[
            AnalysisLedgerEntry(
                label="Rows",
                status="VERIFIED",
                verifier_sql="SELECT COUNT(*) FROM data",
                verifier_value=2,
                reason="Values match.",
            )
        ],
        cleaning_summary=[],
        flagged_columns=[],
        cost_usd=0.01,
        latency_seconds=0.5,
        models_used=["fake-model"],
    )


def _upload(client, filename="data.csv", content=b"email,amount\nperson@example.com,1\n"):
    return client.post(
        "/datasets",
        files={"file": (filename, content, "text/csv")},
    )


def test_upload_masks_pii_and_uses_a_generated_storage_name(tmp_path):
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    with TestClient(app) as client:
        response = _upload(client, r"..\..\outside.csv")

    assert response.status_code == 200
    payload = response.json()
    dataset_id = payload["dataset_id"]
    stored = tmp_path / "uploads" / dataset_id / "dataset.csv"
    assert stored.is_file()
    assert not (tmp_path / "outside.csv").exists()
    assert "person@example.com" not in json.dumps(payload)
    assert payload["profile"]["pii_columns"] == ["email"]


def test_upload_rejects_wrong_file_type(tmp_path):
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    with TestClient(app) as client:
        response = _upload(client, "data.xls", b"not a supported workbook")

    assert response.status_code == 415
    assert response.json() == {"detail": "UNSUPPORTED_FILE_TYPE"}


def test_upload_accepts_xlsx(tmp_path):
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["amount"])
    worksheet.append([3])
    content = BytesIO()
    workbook.save(content)
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    with TestClient(app) as client:
        response = _upload(client, "data.xlsx", content.getvalue())

    assert response.status_code == 200
    assert response.json()["profile"]["row_count"] == 1
    assert (tmp_path / "uploads" / response.json()["dataset_id"] / "dataset.xlsx").is_file()


def test_upload_rejects_content_over_twenty_megabytes(tmp_path):
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    content = b"x" * (MAX_UPLOAD_BYTES + 1)
    with TestClient(app) as client:
        response = _upload(client, "large.csv", content)

    assert response.status_code == 413
    assert response.json() == {"detail": "UPLOAD_TOO_LARGE"}
    assert list((tmp_path / "uploads").iterdir()) == []


def test_ask_rejects_question_longer_than_500_characters(tmp_path):
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    with TestClient(app) as client:
        upload = _upload(client)
        response = client.post(
            f"/datasets/{upload.json()['dataset_id']}/ask",
            json={"question": "q" * 501},
        )

    assert response.status_code == 422
    assert response.json() == {"code": "INVALID_REQUEST"}
    assert "q" * 20 not in response.text


def test_error_responses_do_not_leak_paths_or_keys(tmp_path):
    def fail_with_sensitive_detail(path, question):
        raise RuntimeError(f"{path} TEST_API_KEY_SENTINEL")

    app = create_app(tmp_path / "uploads", fail_with_sensitive_detail)
    with TestClient(app) as client:
        upload = _upload(client)
        response = client.post(
            f"/datasets/{upload.json()['dataset_id']}/ask",
            json={"question": "Count rows"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "ANALYSIS_UNAVAILABLE"}
    assert str(tmp_path) not in response.text
    assert "TEST_API_KEY_SENTINEL" not in response.text


def test_history_persists_analysis_records(tmp_path):
    app = create_app(tmp_path / "uploads", lambda path, question: _result())
    with TestClient(app) as client:
        upload = _upload(client)
        dataset_id = upload.json()["dataset_id"]
        client.post(f"/datasets/{dataset_id}/ask", json={"question": "Count rows"})
        history = client.get(f"/datasets/{dataset_id}/history")

    assert history.status_code == 200
    assert history.json()[0]["question"] == "Count rows"
    assert history.json()[0]["result"]["ledger_entries"][0]["status"] == "VERIFIED"


def test_startup_cleanup_uses_upload_age_even_if_history_is_recent(tmp_path):
    upload_root = tmp_path / "uploads"
    dataset_directory = upload_root / "8c2f086c-d0d2-4c64-a67e-f39df1b8c2ca"
    dataset_directory.mkdir(parents=True)
    dataset_file = dataset_directory / "dataset.csv"
    dataset_file.write_text("value\n1\n", encoding="utf-8")
    history_file = dataset_directory / "history.json"
    history_file.write_text("[]", encoding="utf-8")
    old_timestamp = time.time() - (25 * 60 * 60)
    os.utime(dataset_file, (old_timestamp, old_timestamp))

    _remove_expired_uploads(upload_root)

    assert not dataset_directory.exists()
