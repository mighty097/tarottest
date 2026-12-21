from app.services.cards import find_card, normalize_card_name


def test_card_name_alias_lookup():
    card = find_card("Дурак")
    assert card is not None
    assert card["name_ru"] == "Шут"
    assert find_card("THE FOOL") == card


def test_card_normalization_handles_yo_and_punctuation():
    assert normalize_card_name("Туз, Чашек") == normalize_card_name("Туз Чашек")
    assert normalize_card_name("Ёлка") == normalize_card_name("елка")
