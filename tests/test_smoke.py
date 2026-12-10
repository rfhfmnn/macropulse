import src


def test_smoke_imports_src() -> None:
    """Verify the src package is importable and the test runner works."""
    assert src is not None
