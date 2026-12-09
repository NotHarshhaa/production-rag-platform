"""User feedback endpoints: POST /feedback, GET /feedback, GET /feedback/export."""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.auth import Tenant
from app.api.dependencies import ServiceContainer, get_container
from app.api.schemas import FeedbackCreateRequest, FeedbackOut

router = APIRouter(prefix="/feedback", tags=["feedback"])

_Container = Annotated[ServiceContainer, Depends(get_container)]


def _to_out(item) -> FeedbackOut:
    return FeedbackOut(
        id=item.id,
        tenant_id=item.tenant_id,
        conversation_id=item.conversation_id,
        question=item.question,
        answer=item.answer,
        rating=item.rating,
        comment=item.comment,
        created_at=item.created_at,
    )


@router.post("", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    request: FeedbackCreateRequest, container: _Container, tenant: Tenant
) -> FeedbackOut:
    """Record thumbs-up or thumbs-down feedback for a generated answer."""

    item = container.feedback.create(
        question=request.question,
        answer=request.answer,
        rating=request.rating,
        tenant_id=tenant,
        conversation_id=request.conversation_id,
        comment=request.comment,
    )
    return _to_out(item)


@router.get("", response_model=list[FeedbackOut])
def list_feedback(
    container: _Container, tenant: Tenant, limit: int = 100
) -> list[FeedbackOut]:
    """List recorded feedback for the active tenant."""

    return [_to_out(item) for item in container.feedback.list(tenant, limit=limit)]


@router.get("/export")
def export_feedback_jsonl(container: _Container, tenant: Tenant) -> Response:
    """Export feedback entries as JSONL compatible with evaluation datasets."""

    items = container.feedback.list(tenant, limit=500)
    lines = [
        json.dumps(
            {
                "id": item.id,
                "question": item.question,
                "reference_answer": item.answer if item.rating == "up" else "",
                "rating": item.rating,
                "comment": item.comment or "",
            }
        )
        for item in items
    ]
    body = "\n".join(lines) + ("\n" if lines else "")
    return Response(
        content=body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="feedback.jsonl"'},
    )
