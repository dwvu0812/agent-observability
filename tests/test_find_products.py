"""find_products matches names as customers type them.

The catalog punctuates ("Mt. Cotopaxi T-Shirt", "Long-Sleeve",
"Del Día", "Men's"); customers do not. A raw lowercase substring
match found nothing for those spellings, which also weakened
retrieval ranking and the named-product refusal bypass.
"""

import main


def names(text):
    return [p.name for p in main.find_products(text)]


def test_punctuation_free_spelling_matches():
    assert names("Do you have the Mt Cotopaxi T Shirt?") == [
        "Mt. Cotopaxi T-Shirt - Women's"
    ]
    assert names("Is the Brinco 7 Short in stock?") == [
        'Brinco 7" Short - Solid - Men\'s'
    ]


def test_hyphen_typed_as_space_matches():
    assert names("Solta Long Sleeve Sun Shirt, size M?") == [
        "Solta Long-Sleeve Sun Shirt - Men's"
    ]
    assert names("Zen Garden Tech 5 Panel Hat") == [
        "Zen Garden Tech 5-Panel Hat"
    ]


def test_accent_and_apostrophe_dropped_matches():
    assert "Tasra 26L Travel Pack - Del Día" in names(
        "tasra 26l travel pack del dia"
    )
    # Exact full-name match first; the women's variant only
    # short-matches and must not outrank the one named.
    assert names("Encima Fleece Pullover mens") == [
        "Encima Fleece Pullover - Men's",
        "Encima Fleece Pullover - Women's",
    ]


def test_pasted_whitespace_matches():
    assert names("Allpa 35L\n  Travel   Pack") == ["Allpa 35L Travel Pack"]


def test_generic_phrase_names_no_product():
    # Whole-word matching on the distinctive first words: a generic
    # category phrase must not attach a card or bypass refusal.
    assert names("I need a travel pack") == []
    assert names("any fleece pullover?") == []
    assert names("How much is the Quantum 99X Tent?") == []
