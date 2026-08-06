"""오디오 분석 통합 테스트. librosa가 있어야 돌아간다."""

import numpy as np
import pytest

from chordapp.evaluation import evaluate, evaluate_result, load_lab, segments_to_intervals
from chordapp.models import ChordSegment
from chordapp.theory.chord import Chord

librosa = pytest.importorskip("librosa")

from chordapp.analysis import analyze_audio  # noqa: E402
from chordapp.tools.synth import DEMO_TRACKS, render_track, write_lab, write_wav  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """가장 짧은 데모 하나만 렌더링해서 전 구간을 통과시킨다."""
    track = next(t for t in DEMO_TRACKS if t.name == "minor_loop")
    audio, labels = render_track(track, seed=7)
    out = tmp_path_factory.mktemp("demo")
    wav = out / "minor_loop.wav"
    write_wav(wav, audio)
    write_lab(wav.with_suffix(".lab"), labels)
    return wav


def test_analyze_recovers_the_progression(demo):
    result = analyze_audio(str(demo), separate=False)
    assert result.origin == "audio"
    assert result.tempo == pytest.approx(112, abs=6)
    assert result.key.name() in ("Am", "C")  # 나란한조끼리는 구분이 어렵다
    assert len(result.segments) >= 8

    report = evaluate_result(result, demo.with_suffix(".lab"))
    assert report.scores["triad"] > 0.85

    # 코드 순서 자체는 정확히 나와야 한다
    names = [s.chord.name() for s in result.segments]
    assert names[:4] == ["Am", "F", "C", "G"]


def test_segments_are_contiguous_and_ordered(demo):
    result = analyze_audio(str(demo), separate=False)
    for a, b in zip(result.segments, result.segments[1:]):
        assert a.end == pytest.approx(b.start, abs=1e-6)
        assert a.chord != b.chord
    assert result.segments[0].start == pytest.approx(0.0, abs=1e-6)


def test_beat_grid_covers_the_start_without_a_fake_beat(demo):
    """도입부가 빠지면 안 되지만, 격자에 0.0을 억지로 끼워 넣어도 안 된다.

    0.0을 끼워 넣으면 그 한 박이 격자 위상을 밀어서 다운비트 추정이 통째로
    어긋난다. 대신 첫 코드 구간을 0까지 늘려서 도입부를 덮는다.
    """
    result = analyze_audio(str(demo), separate=False)
    period = float(np.median(np.diff(result.beat_times)))

    assert result.beat_times[0] < period          # 첫 박이 한 박 안에 있다
    assert result.segments[0].start == pytest.approx(0.0, abs=1e-6)
    assert all(b < a for a, b in zip(result.beat_times[1:], result.beat_times))

    gaps = np.diff(result.beat_times)
    assert gaps.min() > period * 0.5, "격자에 비정상적으로 짧은 박이 있다"


def test_key_override_is_respected(demo):
    from chordapp.theory.key import Key

    result = analyze_audio(str(demo), key_override=Key.parse("Eb"), separate=False)
    assert result.key.name() == "Eb"


def test_tapped_grid_is_uniform_and_anchored(demo):
    """탭 템포로 찍으면 그 격자를 그대로 쓴다.

    오디오만으로는 4/4의 4분음표와 12/8의 점4분음표를 구별할 수 없다
    (실측: 온셋 간격이 두 해석에 똑같이 들어맞았다). 사람이 확정한 격자를
    추적기가 다시 흔들면 안 된다.
    """
    from chordapp.analysis.audio import HOP, SR, extract_features

    feats = extract_features(str(demo), tempo_override=46.5, beat_offset=2.0)
    assert feats.tempo == pytest.approx(46.5)

    # 프레임 양자화(HOP/SR ≈ 23ms) 말고는 완전 균등해야 한다
    tolerance = 1.5 * HOP / SR
    gaps = np.diff(feats.beat_times)
    assert np.abs(gaps - 60.0 / 46.5).max() < tolerance

    downbeat = feats.beat_times[int(np.atleast_1d(feats.downbeat_indices).min())]
    assert downbeat == pytest.approx(2.0, abs=tolerance)


def test_downbeat_phase_is_correct(demo):
    """마디 첫 박을 맞혀야 한다.

    마디 번호·마디 스냅·마디별 표기·박자 기반 전이확률이 전부 여기에 의존한다.
    한때 5곡 전부 틀렸는데(스네어 백비트를 마디 첫 박으로 오인) 티가 안 났다.
    """
    import numpy as np

    from chordapp.analysis.audio import extract_features
    from chordapp.tools.synth import DEMO_TRACKS

    track = next(t for t in DEMO_TRACKS if t.name == "minor_loop")
    feats = extract_features(str(demo))

    beat_dur = 60.0 / track.bpm
    # 격자가 몇 번째 박에서 시작하는지에 따라 정답 위상이 달라진다
    grid_offset = int(round(feats.beat_times[0] / beat_dur)) % track.beats_per_bar
    expected = (track.beats_per_bar - grid_offset) % track.beats_per_bar

    assert int(np.atleast_1d(feats.downbeat_indices).min()) == expected


def test_bars_are_a_beat_grid(demo):
    """마디마다 박 수만큼 칸이 있어야 코드가 몇 박째인지 읽을 수 있다."""
    result = analyze_audio(str(demo), separate=False)
    bars = result.bars()
    assert bars, "마디가 하나도 안 나오면 안 된다"

    for bar in bars:
        assert len(bar["slots"]) == result.beats_per_bar
        assert [s["beat"] for s in bar["slots"]] == list(range(1, result.beats_per_bar + 1))
        assert bar["end"] > bar["start"]

    numbers = [b["bar"] for b in bars]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)

    # minor_loop은 마디마다 코드가 하나씩 바뀐다 → 1박에 코드, 나머지는 이어짐
    assert [b["slots"][0]["chord"] for b in bars[:4]] == ["Am", "F", "C", "G"]
    for bar in bars[:4]:
        assert [s["chord"] for s in bar["slots"][1:]] == [None] * (result.beats_per_bar - 1)


def test_bar_slots_show_where_a_chord_lands():
    """반 마디마다 바뀌면 1박과 3박에 코드가 찍혀야 한다."""
    from chordapp.models import AnalysisResult
    from chordapp.theory.key import Key

    result = AnalysisResult(
        source="t", duration=4.0, tempo=120.0, key=Key.parse("C"), key_confidence=1.0,
        segments=[
            ChordSegment(0.0, 2.0, Chord.parse("C"), 1.0, 1.0),
            ChordSegment(2.0, 4.0, Chord.parse("Am"), 1.0, 1.0),
        ],
        downbeats=[0.0, 4.0], beats_per_bar=4,
    )
    slots = result.bars()[0]["slots"]
    assert [s["chord"] for s in slots] == ["C", None, "Am", None]

    # 칸마다 자기 시간 범위를 들고 있어야 그 박에서 코드를 갈라낼 수 있다
    assert [s["start"] for s in slots] == [0.0, 1.0, 2.0, 3.0]
    assert [s["end"] for s in slots] == [1.0, 2.0, 3.0, 4.0]
    # 새 코드를 넣으면 원래 코드가 끝나던 데까지 적용된다
    assert [s["segment_end"] for s in slots] == [2.0, 2.0, 4.0, 4.0]


def test_bar_slots_land_on_real_beats():
    """칸 경계는 검출된 비트여야 한다. 마디 길이를 균등 분할하면 안 된다.

    첫 마디를 곡 시작까지 당기면 그 마디만 길어진다. 그 길이를 4등분하면
    칸이 실제 박에서 밀리고, 코드가 시작하는 시각이 앞 칸 안쪽에 들어간다.
    그러면 그 칸을 눌러도 교정 범위가 코드 시작보다 앞서서 **분리가 아니라
    교체**가 된다 — 사용자가 "한 블럭이라 분리가 안 된다"고 본 증상이다.
    """
    from chordapp.models import AnalysisResult
    from chordapp.theory.key import Key

    # 첫 비트가 0.7초, 이후 0.87초 간격 (실제 <기다리다> 격자)
    beats = [0.7 + 0.87 * i for i in range(12)]
    result = AnalysisResult(
        source="t", duration=beats[-1] + 0.87, tempo=69.0,
        key=Key.parse("C"), key_confidence=1.0,
        segments=[
            ChordSegment(0.0, beats[2], Chord.parse("Fmaj7"), 1.0, 1.0),
            ChordSegment(beats[2], beats[4], Chord.parse("G6"), 1.0, 1.0),
            ChordSegment(beats[4], beats[8], Chord.parse("Em7"), 1.0, 1.0),
        ],
        beat_times=beats, downbeats=[beats[0], beats[4], beats[8]],
        beats_per_bar=4,
    )
    bars = result.bars()

    # 모든 칸 경계가 비트 위에 있어야 한다 (첫 칸만 곡 시작까지 앞으로 늘어남)
    starts = [s["start"] for bar in bars for s in bar["slots"]]
    assert starts[0] == 0.0
    for value in starts[1:]:
        assert min(abs(value - b) for b in beats) < 1e-3, f"{value}는 비트가 아니다"

    # 코드가 바뀌는 시각이 칸 시작과 정확히 맞아야 분리 지점이 생긴다
    assert round(beats[2], 3) in starts


def test_editing_a_middle_slot_splits_the_segment():
    """한 코드로 묶인 구간을 중간 박에서 갈라낼 수 있어야 한다."""
    from chordapp.service.corrections import Correction, apply_corrections

    segments = [ChordSegment(0.0, 4.0, Chord.parse("Am"), 1.0, 1.0)]
    # 3박(2.0초)째 칸에 F를 넣으면 거기서부터 구간 끝까지 F
    split = apply_corrections(segments, [Correction(2.0, 4.0, "F")])
    assert [(s.start, s.end, s.chord.name()) for s in split] == [
        (0.0, 2.0, "Am"), (2.0, 4.0, "F"),
    ]


def test_four_chords_fit_in_one_bar():
    """4/4 한 마디의 네 박에 각각 다른 코드를 넣을 수 있어야 한다.

    한때 교정된 조각을 이후 교정이 못 건드리게 막아놨었다. 그래서 2박을 고치면
    그 교정이 마디 끝까지 덮어버려 3·4박은 눌러도 아무 일이 없었다. 사용자
    눈에는 "앞 박과 한 블럭이라 분리가 안 된다"로 보인다.
    """
    from chordapp.service.corrections import Correction, apply_corrections

    bar = [ChordSegment(0.0, 4.0, Chord.parse("Am"), 1.0, 1.0)]   # 한 마디 = 한 코드
    # 사용자가 2박 → 3박 → 4박 순서로 고친다. 그때마다 교정 범위는 그 시점의
    # 구간 끝까지다 (화면이 넘기는 segment_end).
    fixes = [
        Correction(1.0, 4.0, "F",  created_at=100.0),
        Correction(2.0, 4.0, "C",  created_at=200.0),
        Correction(3.0, 4.0, "G",  created_at=300.0),
    ]
    out = apply_corrections(bar, fixes)
    assert [(s.start, s.end, s.chord.name()) for s in out] == [
        (0.0, 1.0, "Am"), (1.0, 2.0, "F"), (2.0, 3.0, "C"), (3.0, 4.0, "G"),
    ]


def test_later_correction_wins_over_earlier_overlap():
    """겹치는 교정은 나중에 만든 쪽이 이긴다 — 방금 한 수정이 막히면 안 된다."""
    from chordapp.service.corrections import Correction, apply_corrections

    bar = [ChordSegment(0.0, 4.0, Chord.parse("Am"), 1.0, 1.0)]
    out = apply_corrections(bar, [
        Correction(0.0, 4.0, "F", created_at=100.0),   # 마디 전체를 F로
        Correction(2.0, 4.0, "C", created_at=200.0),   # 뒤에 절반만 C로 덮어쓰기
    ])
    assert [(s.start, s.end, s.chord.name()) for s in out] == [
        (0.0, 2.0, "F"), (2.0, 4.0, "C"),
    ]


def test_correction_order_follows_creation_not_position():
    """뒤쪽 박을 먼저 고치고 앞쪽 박을 나중에 고쳐도 둘 다 남는다."""
    from chordapp.service.corrections import Correction, apply_corrections

    bar = [ChordSegment(0.0, 4.0, Chord.parse("Am"), 1.0, 1.0)]
    out = apply_corrections(bar, [
        Correction(2.0, 4.0, "C", created_at=300.0),   # 3박을 먼저 고쳤고
        Correction(1.0, 2.0, "F", created_at=400.0),   # 2박을 나중에 고쳤다
    ])
    assert [(s.start, s.end, s.chord.name()) for s in out] == [
        (0.0, 1.0, "Am"), (1.0, 2.0, "F"), (2.0, 4.0, "C"),
    ]


# --- 평가 코드 자체 ---------------------------------------------------

def test_evaluate_perfect_match():
    reference = [(0.0, 2.0, Chord.parse("C")), (2.0, 4.0, Chord.parse("G"))]
    report = evaluate(reference, reference, name="t")
    assert report.scores["triad"] == pytest.approx(1.0)
    assert report.confusions == []


def test_evaluate_penalises_wrong_quality_only_at_seventh_level():
    reference = [(0.0, 2.0, Chord.parse("Dm7"))]
    estimate = [(0.0, 2.0, Chord.parse("Dm"))]
    report = evaluate(reference, estimate)
    assert report.scores["root"] == pytest.approx(1.0)
    assert report.scores["triad"] == pytest.approx(1.0)
    assert report.scores["seventh"] == pytest.approx(0.0)


def test_lab_roundtrip(tmp_path):
    path = tmp_path / "x.lab"
    write_lab(path, [(0.0, 1.5, "C"), (1.5, 3.0, "Am7"), (3.0, 4.0, "N")])
    intervals = load_lab(path)
    assert [c.name() if c else None for _, _, c in intervals] == ["C", "Am7", None]
