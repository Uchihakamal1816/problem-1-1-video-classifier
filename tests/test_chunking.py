import numpy as np

from vclf.chunking import drift_candidates, fixed_windows, segment
from vclf.vad import SR, SpeechInfo, energy_vad, quiet_gaps


def test_segment_cuts_at_strongest_candidate_in_window():
    cands = [(25.0, 0.6, "pause"), (35.0, 2.5, "pause"), (70.0, 1.0, "pause")]
    chunks = segment(100.0, cands, min_len=20, max_len=40)
    assert chunks[0].end == 35.0 and chunks[0].reason == "pause"
    assert chunks[-1].end == 100.0 and chunks[-1].reason == "end"
    assert all(c.length <= 40 + 1e-6 for c in chunks)


def test_segment_forces_cut_when_no_candidate():
    chunks = segment(100.0, [], min_len=10, max_len=30)
    assert [c.reason for c in chunks[:3]] == ["forced"] * 3
    assert abs(chunks[0].end - 30.0) < 1e-9


def test_segment_overlap_extends_next_chunk_backwards():
    chunks = segment(100.0, [], min_len=10, max_len=30, overlap=2.0)
    assert chunks[1].start == chunks[0].end - 2.0 and chunks[0].start == 0.0


def test_segment_merges_tiny_tail():
    chunks = segment(61.0, [], min_len=20, max_len=30)
    assert chunks[-1].length >= 10 and chunks[-1].end == 61.0


def test_fixed_windows_cover_video_with_overlap():
    w = fixed_windows(25.0, 10.0, 2.0)
    assert w[0].start == 0 and w[-1].end == 25.0
    assert all(b.start == a.end - 2.0 for a, b in zip(w, w[1:]))


def test_pauses_and_speech_ratio():
    s = SpeechInfo(duration=10.0, segments=[(0.0, 2.0), (2.2, 4.0), (6.0, 8.0)])
    assert s.pauses(min_pause=0.5) == [(4.0, 6.0)]
    assert abs(s.speech_ratio - 0.58) < 1e-9
    assert s.in_speech(1.0) and not s.in_speech(5.0)


def _tone_with_silence():
    t = np.arange(SR * 2) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    return np.concatenate([tone, np.zeros(SR * 2, np.float32) + 1e-4, tone])


def test_energy_vad_finds_two_segments():
    segs = energy_vad(_tone_with_silence())
    assert len(segs) == 2
    assert abs(segs[0][1] - 2.0) < 0.1 and abs(segs[1][0] - 4.0) < 0.1


def test_quiet_gaps_finds_the_silence():
    gaps = quiet_gaps(_tone_with_silence(), min_gap=1.0)
    assert len(gaps) == 1 and abs(gaps[0][0] - 2.0) < 0.2 and abs(gaps[0][1] - 4.0) < 0.2


def test_drift_candidates_flag_activity_change():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    emb = np.stack([a] * 6 + [b] * 6)
    c = drift_candidates(np.arange(12) * 3.0, emb, window=3, min_drop=0.5)
    assert c and c[0][0] == 18.0
