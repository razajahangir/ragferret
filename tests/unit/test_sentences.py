from rag_service.chunking.sentences import iter_sentences, split_sentences


def test_basic_spanish_and_english():
    text = "Abrimos a las nueve. ¿Tienen parking? Sí, gratuito. We also speak English! Great."
    assert split_sentences(text) == [
        "Abrimos a las nueve.", "¿Tienen parking?", "Sí, gratuito.", "We also speak English!", "Great.",
    ]


def test_abbreviations_and_initials_do_not_split():
    text = "La Dra. García atiende en la Avda. Diagonal, p. ej. los lunes. Mr. J. Smith, e.g. on Fridays, too."
    assert split_sentences(text) == [
        "La Dra. García atiende en la Avda. Diagonal, p. ej. los lunes.",
        "Mr. J. Smith, e.g. on Fridays, too.",
    ]


def test_decimals_lowercase_continuation_and_quotes():
    text = 'Cuesta 3.50 euros. el resto va aparte. Dijo: «Vale.» Luego se fue.'
    assert split_sentences(text) == ["Cuesta 3.50 euros. el resto va aparte.", "Dijo: «Vale.»", "Luego se fue."]


def test_soft_wraps_hyphenation_paragraphs_and_lists():
    text = "Primera línea que\nsigue aquí. Más infor-\nmación.\n\nHorario:\n- Lunes de 9 a 14\n- Martes cerrado\n1. Uno"
    pairs = list(iter_sentences(text))
    assert pairs == [
        ("Primera línea que sigue aquí.", True),
        ("Más información.", False),
        ("Horario:", True),
        ("- Lunes de 9 a 14", True),
        ("- Martes cerrado", True),
        ("1. Uno", True),
    ]


def test_empty():
    assert split_sentences("") == []
    assert split_sentences("  \n\n  ") == []
