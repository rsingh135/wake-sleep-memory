from pab.intents import INTENTS, normalize_intent


def test_fourteen_categories() -> None:
    assert len(INTENTS) == len(set(INTENTS)) == 14


def test_normalize_handles_case_language_and_noise() -> None:
    assert normalize_intent("coding & programming") == "Coding & Programming"
    assert normalize_intent("翻译") == "Translation"
    assert normalize_intent("Intent: Data Analysis (pivot tables)") == "Data Analysis"
    assert normalize_intent("") == "Uncategorized"
    assert normalize_intent("something else") == "Uncategorized"
