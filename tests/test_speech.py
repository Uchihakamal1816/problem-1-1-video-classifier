import numpy as np

from vclf.speech import parse_srt, speech_features, union_length

SRT = """1
00:00:00,000 --> 00:00:10,000
<font color="white">hello there world</font>

2
00:00:05,000 --> 00:00:15,000
<font color="white">hello there world</font>
general kenobi

3
00:00:30,000 --> 00:00:40,000
bye
"""


def test_parse_strips_tags_and_dedupes_rolling_lines():
    iv, lines = parse_srt(SRT)
    assert len(iv) == 3
    assert lines == ["hello there world", "general kenobi", "bye"]


def test_union_merges_overlaps():
    assert union_length([(0, 10), (5, 15), (30, 40)]) == 25


def test_features(tmp_path):
    p = tmp_path / "v.srt"
    p.write_text(SRT)
    f = speech_features(p, duration_s=60)
    assert f[0] == 1 and np.isclose(f[1], 6.0) and np.isclose(f[2], 25 / 60)


def test_missing_file_gives_zeros(tmp_path):
    assert (speech_features(tmp_path / "none.srt", 60) == 0).all()
