import re

from pydantic import BaseModel, Field, model_validator

_ABSENT_AFTER = re.compile(
    r"^\s*(?:[-—–:,]\s*)?(?:\(\s*)?(?:здесь\s+)?"
    r"(?:отсутств\w*|не\s+(?:выпал\w*|присутств\w*|появил\w*)|нет\b|не\s+было\s+выбран\w*)",
    re.IGNORECASE,
)
_ABSENT_BEFORE = re.compile(
    r"(?:не\s+(?:выпал\w*|присутств\w*|появил\w*)|отсутств\w*|нет)\s+"
    r"(?:здесь\s+)?(?:карта\s+)?$",
    re.IGNORECASE,
)


def has_positive_card_mention(text: str, card_name: str) -> bool:
    """Return true for a card reference, but not when the text says it is absent."""
    for match in re.finditer(re.escape(card_name), text, flags=re.IGNORECASE):
        before = text[max(0, match.start() - 48) : match.start()]
        after = text[match.end() : match.end() + 56]
        if _ABSENT_BEFORE.search(before) or _ABSENT_AFTER.match(after):
            continue
        return True
    return False


class SpreadPosition(BaseModel):
    n: int = Field(ge=1, le=14)
    title: str = Field(min_length=1, max_length=100)
    meaning: str = Field(min_length=1, max_length=500)


class SpreadProposal(BaseModel):
    mode: str
    spread_id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    positions: list[SpreadPosition] = Field(min_length=1, max_length=14)

    @model_validator(mode="after")
    def consecutive_positions(self):
        if [p.n for p in self.positions] != list(range(1, len(self.positions) + 1)):
            raise ValueError("Номера позиций должны идти подряд с единицы")
        if self.mode not in {"use_existing", "custom"}:
            raise ValueError("Неизвестный режим расклада")
        return self


def validate_interpretation(text: str, card_names: list[str], max_chars: int = 2500) -> list[str]:
    flags: list[str] = []
    if len(text) > max_chars:
        flags.append("Текст длиннее заданного лимита")
    missing = [name for name in card_names if not has_positive_card_mention(text, name)]
    if missing:
        flags.append("Не упомянуты карты: " + ", ".join(missing))
    return flags
