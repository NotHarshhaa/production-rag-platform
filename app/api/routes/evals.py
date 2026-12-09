"""Evaluation report browsing endpoints: GET /evals/reports, GET /evals/reports/{name}."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from app.api.auth import Tenant

router = APIRouter(prefix="/evals", tags=["evaluation"])

_REPORTS_DIR = Path("evals/reports")


@router.get("/reports")
def list_eval_reports(_tenant: Tenant) -> list[dict]:
    """List saved evaluation reports sorted newest-first."""

    if not _REPORTS_DIR.is_dir():
        return []
    reports = []
    for path in sorted(_REPORTS_DIR.glob("report-*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            reports.append(
                {
                    "filename": path.name,
                    "timestamp": data.get("timestamp", ""),
                    "dataset": data.get("dataset", ""),
                    "summary": data.get("summary", {}),
                    "config": data.get("config", {}),
                }
            )
        except Exception:
            continue
    return reports


@router.get("/reports/{filename}")
def get_eval_report(filename: str, _tenant: Tenant) -> dict:
    """Fetch a full evaluation report by filename."""

    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".json"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report filename",
        )
    target = _REPORTS_DIR / safe_name
    if not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report {safe_name} not found",
        )
    return json.loads(target.read_text(encoding="utf-8"))
