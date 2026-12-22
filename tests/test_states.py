import pytest

from app.core.states import RequestStatus, transition


def test_valid_request_flow():
    status = transition(RequestStatus.NEW, RequestStatus.SPREAD_PENDING)
    status = transition(status, RequestStatus.SPREAD_READY)
    status = transition(status, RequestStatus.CARDS_PENDING)
    status = transition(status, RequestStatus.INTERPRETING)
    status = transition(status, RequestStatus.DRAFT_READY)
    status = transition(status, RequestStatus.SPREAD_READY)
    status = transition(status, RequestStatus.CARDS_PENDING)
    status = transition(status, RequestStatus.INTERPRETING)
    status = transition(status, RequestStatus.DRAFT_READY)
    assert transition(status, RequestStatus.SENT) == RequestStatus.SENT


@pytest.mark.parametrize("source,target", [("new", "sent"), ("sent", "new"), ("rejected", "sent")])
def test_invalid_transitions(source, target):
    with pytest.raises(ValueError):
        transition(source, target)
