from enum import StrEnum


class RequestStatus(StrEnum):
    NEW = "new"
    SPREAD_PENDING = "spread_pending"
    SPREAD_READY = "spread_ready"
    CARDS_PENDING = "cards_pending"
    INTERPRETING = "interpreting"
    DRAFT_READY = "draft_ready"
    SENT = "sent"
    REJECTED = "rejected"
    FAILED = "failed"
    SENSITIVE_REVIEW = "sensitive_review"


TRANSITIONS: dict[RequestStatus, set[RequestStatus]] = {
    RequestStatus.NEW: {
        RequestStatus.SPREAD_PENDING,
        RequestStatus.SPREAD_READY,
        RequestStatus.REJECTED,
        RequestStatus.FAILED,
        RequestStatus.SENSITIVE_REVIEW,
    },
    RequestStatus.SPREAD_PENDING: {
        RequestStatus.SPREAD_READY,
        RequestStatus.FAILED,
        RequestStatus.REJECTED,
    },
    RequestStatus.SENSITIVE_REVIEW: {
        RequestStatus.SPREAD_READY,
        RequestStatus.REJECTED,
        RequestStatus.FAILED,
    },
    RequestStatus.SPREAD_READY: {
        RequestStatus.CARDS_PENDING,
        RequestStatus.REJECTED,
        RequestStatus.FAILED,
    },
    RequestStatus.CARDS_PENDING: {
        RequestStatus.INTERPRETING,
        RequestStatus.REJECTED,
        RequestStatus.FAILED,
    },
    RequestStatus.INTERPRETING: {RequestStatus.DRAFT_READY, RequestStatus.FAILED},
    RequestStatus.DRAFT_READY: {
        RequestStatus.SPREAD_READY,
        RequestStatus.INTERPRETING,
        RequestStatus.SENT,
        RequestStatus.REJECTED,
    },
    RequestStatus.SENT: set(),
    RequestStatus.REJECTED: set(),
    RequestStatus.FAILED: {
        RequestStatus.SPREAD_PENDING,
        RequestStatus.INTERPRETING,
        RequestStatus.REJECTED,
    },
}


def transition(current: RequestStatus | str, target: RequestStatus | str) -> RequestStatus:
    source, destination = RequestStatus(current), RequestStatus(target)
    if destination not in TRANSITIONS[source]:
        raise ValueError(f"Недопустимый переход заявки: {source.value} -> {destination.value}")
    return destination
