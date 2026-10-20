import pytest

from vclf.frames import contact_sheet, sample_frames, uniform_timestamps


def test_uniform_timestamps_are_segment_centres():
    assert uniform_timestamps(10, 5) == [1, 3, 5, 7, 9]


def test_uniform_timestamps_rejects_zero():
    with pytest.raises(ValueError):
        uniform_timestamps(10, 0)


@pytest.mark.parametrize("mode", ["keyframe", "exact"])
def test_sample_frames_count_and_order(tiny_video, mode):
    s = sample_frames(tiny_video, n=8, mode=mode)
    assert len(s.frames) == 8 and len(s.timestamps) == 8
    assert s.timestamps == sorted(s.timestamps)
    assert 9.5 < s.duration < 10.5
    assert all(f.mode == "RGB" for f in s.frames)


def test_exact_mode_hits_targets(tiny_video):
    s = sample_frames(tiny_video, n=5, mode="exact")
    for got, want in zip(s.timestamps, uniform_timestamps(s.duration, 5)):
        assert abs(got - want) <= 1 / 25 + 1e-6


def test_keyframe_mode_lands_on_gop_boundaries(tiny_video):
    s = sample_frames(tiny_video, n=5, mode="keyframe")
    assert all(abs(t / 2 - round(t / 2)) < 1e-6 for t in s.timestamps)  # GOP = 2 s


def test_max_side_downscales(tiny_video):
    s = sample_frames(tiny_video, n=2, max_side=100)
    assert max(s.frames[0].size) <= 100


def test_contact_sheet_size(tiny_video):
    sheet = contact_sheet(sample_frames(tiny_video, n=8), cols=4, tile=100)
    assert sheet.size == (400, 200)


def test_contact_sheet_with_title_adds_header(tiny_video):
    sheet = contact_sheet(sample_frames(tiny_video, n=8), cols=4, tile=100, title="abc123")
    assert sheet.size == (400, 236)
    assert sheet.getpixel((390, 5)) == (255, 220, 0)  # header bar colour
