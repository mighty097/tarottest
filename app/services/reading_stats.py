from datetime import UTC, datetime
from difflib import SequenceMatcher


def build_edit_stats(
    draft: str,
    final: str,
    structured: dict | None = None,
    generated_positions: dict[str, str] | None = None,
) -> dict:
    """Store lengths and edit counts only; never include the user's question."""
    if generated_positions is not None:
        original_by_id = {
            str(position_id): str(value).strip()
            for position_id, value in generated_positions.items()
        }
        final_by_id = {
            str(item.get("position_id")): str(item.get("interpretation", "")).strip()
            for item in (structured or {}).get("positions", [])
            if item.get("position_id") is not None
        }
        edited = sum(
            bool(original) and final_by_id.get(position_id, "") != original
            for position_id, original in original_by_id.items()
        )
        total = len(original_by_id)
    else:
        positions = (structured or {}).get("positions", [])
        original_fields = [str(item.get("interpretation", "")).strip() for item in positions]
        edited = sum(bool(original) and original not in final for original in original_fields)
        total = len(original_fields)
    return {
        "draft_length": len(draft),
        "final_length": len(final),
        "similarity": round(SequenceMatcher(None, draft, final).ratio(), 4),
        "edited_positions": edited,
        "total_positions": total,
        "edited_position_share": round(edited / total, 4) if total else None,
        "sent_at": datetime.now(UTC).isoformat(),
    }
