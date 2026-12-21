from app.services.card_line_parser import parse_card_line
from app.services.catalog import catalog


def test_card_line_parser_resolves_aliases_and_reversed_suffixes():
    cards, _, _ = catalog("jane_austen")
    result = parse_card_line(
        "Тройка Подсвечников, Четвёрка Монет (п), Леди Монет ↓",
        cards,
        expected_positions=3,
    )

    assert result["errors"] == []
    assert [item["card_id"] for item in result["draws"]] == [
        "candles_03",
        "coins_04",
        "coins_lady",
    ]
    assert [item["reversed"] for item in result["draws"]] == [False, True, True]


def test_card_line_parser_reports_each_unrecognized_item_and_count_mismatch():
    cards, _, _ = catalog("jane_austen")
    result = parse_card_line("Тройка Подсвечников, несуществующая карта", cards, 3)

    assert len(result["draws"]) == 1
    assert any("ожидалось 3" in item.casefold() for item in result["errors"])
    assert any("несуществующая карта" in item for item in result["errors"])


def test_card_line_parser_rejects_duplicate_card():
    cards, _, _ = catalog("jane_austen")
    result = parse_card_line("Тройка Подсвечников, Тройка Жезлов", cards, 2)

    assert len(result["draws"]) == 1
    assert any("уже использована" in item for item in result["errors"])
