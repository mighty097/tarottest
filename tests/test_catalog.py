from app.services.catalog import available_decks, catalog, deck_directory


def test_dataset_counts_and_aliases():
    cards, spreads, knowledge = catalog()
    assert len(cards) == 78
    assert len(spreads) == 26
    assert spreads[0]["id"] == "what_will_happen_period_6"
    assert len(spreads[0]["positions"]) == 6
    assert spreads[0]["timeframe_required"] is True
    assert len(knowledge) == 113
    assert all("name_ru" in card and "aliases_ru" in card for card in cards)


def test_deck_catalog_is_data_driven():
    decks = available_decks()
    assert {item["id"] for item in decks} == {"jane_austen"}
    assert deck_directory("jane_austen").name == "data"
    try:
        deck_directory("../outside")
    except ValueError:
        pass
    else:
        raise AssertionError("deck id traversal must be rejected")


def test_catalog_rejects_unknown_deck():
    try:
        catalog("not-installed")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("unknown deck must not silently use the default deck")
