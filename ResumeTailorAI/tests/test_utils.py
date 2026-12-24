from src.pdf_compiler import sanitize_filename


def test_basic():
    assert sanitize_filename("Tudip Technologies Pvt. Ltd.") == "Tudip_Technologies_Pvt_Ltd"


def test_empty_and_symbols():
    assert sanitize_filename("!!!") == "application"
    assert sanitize_filename("") == "application"


def test_long_truncated():
    assert len(sanitize_filename("A" * 200)) <= 80
