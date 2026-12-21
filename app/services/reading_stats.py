from datetime import UTC, datetime
from difflib import SequenceMatcher


def build_edit_stats(draft: str, final: str) -> dict:
    """Store lengths and textual similarity only; never include the user's question."""
    return {
        "draft_length": len(draft),
        "final_length": len(final),
        "similarity": round(SequenceMatcher(None, draft, final).ratio(), 4),
        "sent_at": datetime.now(UTC).isoformat(),
    }
