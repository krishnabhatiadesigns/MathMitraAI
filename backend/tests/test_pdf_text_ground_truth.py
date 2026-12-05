from backend.evaluate_pdf_text_ground_truth import (
    edit_distance,
    normalize_text,
    split_ground_truth,
)


def test_split_ground_truth_preserves_marked_pages(tmp_path) -> None:
    text_path = tmp_path / "pages.txt"
    text_path.write_text(
        "===== [PDF page 1] =====\nFirst page\n"
        "===== [PDF page 3] =====\nThird page\n",
        encoding="utf-8",
    )

    pages = split_ground_truth(text_path)

    assert pages == {1: "First page", 3: "Third page"}


def test_normalize_text_removes_urls_and_whitespace() -> None:
    assert normalize_text(
        "Hello,&amp;  World!\nhttps://example.com"
    ) == "hello, world"


def test_edit_distance_calculates_character_edits() -> None:
    assert edit_distance("kitten", "sitting") == 3
