from PIL import Image

from vclf.gallery import GREEN, RED, ROW_H, WIDTH, Row, render_pages, render_row


def _row(truth="a", zs="a", probe="b"):
    frames = [Image.new("RGB", (320, 180), (10, 10, 10)), Image.new("RGB", (100, 200), (200, 0, 0))]
    return Row("vid1", "TEST", truth, zs, probe, frames)


def test_row_has_expected_size_and_colours():
    img = render_row(_row(truth="a", zs="a", probe="b"))
    assert img.size == (WIDTH, ROW_H)
    # zero-shot box (matches truth) is green, probe box (wrong) is red; sample inside each box
    zs_x, probe_x, y = WIDTH - 2 * 213 + 100, WIDTH - 213 + 100, ROW_H - 20
    assert img.getpixel((zs_x, y)) == GREEN and img.getpixel((probe_x, y)) == RED


def test_pages_split_rows_and_count_correct():
    rows = [_row(zs="a", probe="a") for _ in range(7)] + [_row(zs="x", probe="a") for _ in range(3)]
    pages = render_pages(rows, per_page=4, title="t")
    assert len(pages) == 3
    assert pages[0].height > pages[2].height  # last page has 2 rows
