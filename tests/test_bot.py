from bot.telegram import split_telegram_text


def test_telegram_chunks_preserve_text_and_limit():
    source = ("Первый абзац.\n\n" + "слово " * 1200).strip()
    chunks = split_telegram_text(source, limit=1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert "Первый абзац." in chunks[0]
    assert "слово" in "".join(chunks)


def test_long_single_word_is_split():
    chunks = split_telegram_text("x" * 250, limit=100)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
