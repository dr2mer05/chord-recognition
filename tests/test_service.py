import json

import pytest

from chordapp.models import AnalysisResult, ChordSegment
from chordapp.service.cache import AnalysisCache, file_fingerprint
from chordapp.service.chord_db import LocalJsonDatabase, normalize_query
from chordapp.theory.chord import Chord
from chordapp.theory.key import Key


def _result() -> AnalysisResult:
    return AnalysisResult(
        source="t.wav", duration=8.0, tempo=120.0, key=Key.parse("C"), key_confidence=0.8,
        segments=[
            ChordSegment(0.0, 4.0, Chord.parse("C"), 0.9, 1.0, 1, 1),
            ChordSegment(4.0, 8.0, Chord.parse("G7"), 0.7, 0.8, 2, 1),
        ],
        beat_times=[0.0, 2.0, 4.0, 6.0], downbeats=[0.0, 4.0], recognizers=["x"],
    )


def test_result_dict_roundtrip():
    original = _result()
    restored = AnalysisResult.from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()


def test_uncertain_segments_flags_low_agreement():
    result = _result()
    result.segments[1].agreement = 0.3
    assert result.uncertain_segments() == [1]


def test_cache_roundtrip(tmp_path):
    cache = AnalysisCache(tmp_path / "c.sqlite3")
    key = cache.make_key("audio", "fingerprint", vocabulary="standard")
    assert cache.get(key) is None
    cache.put(key, "audio", _result().to_dict())
    assert cache.get(key)["tempo"] == 120.0
    assert cache.stats()["entries"] == 1
    assert cache.stats()["hits"] == 1


def test_cache_key_depends_on_options(tmp_path):
    cache = AnalysisCache(tmp_path / "c.sqlite3")
    a = cache.make_key("audio", "fp", vocabulary="standard")
    b = cache.make_key("audio", "fp", vocabulary="extended")
    assert a != b


def test_fingerprint_ignores_filename(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"same"), b.write_bytes(b"same")
    assert file_fingerprint(a) == file_fingerprint(b)


@pytest.mark.parametrize("artist,title", [
    ("The Beatles", "Let It Be"),
    ("the  beatles", "let it be (remastered)"),
    ("The Beatles!", "Let It Be [2009 Remaster]"),
])
def test_query_normalization(artist, title):
    assert normalize_query(artist, title) == "the beatles|let it be"


def test_local_database_lookup(tmp_path):
    path = tmp_path / "db.json"
    path.write_text(json.dumps([{
        "artist": "Demo", "title": "Loop", "key": "C", "bpm": 120, "beats_per_bar": 4,
        "chords": [["C", 4], ["Am", 4], ["F", 4], ["G", 4]],
    }]), encoding="utf-8")

    db = LocalJsonDatabase(path)
    assert len(db) == 1
    assert db.lookup("nobody", "nothing") is None

    result = db.lookup("DEMO", "loop")
    assert result is not None
    assert result.origin == "database"
    assert [s.chord.name() for s in result.segments] == ["C", "Am", "F", "G"]
    assert result.duration == pytest.approx(8.0)
    assert result.segments[1].bar == 2


def test_meter_changes_reshape_the_bar_grid(tmp_path):
    """곡 중간 변박. 지정한 마디부터 다음 지정 전까지 적용된다.

    <기다리다>는 36마디가 2/4이고 37마디부터 다시 4/4다. 곡 전체에 박수를
    하나만 두면 그 뒤 마디 번호가 통째로 밀려서, 사용자가 아는 마디와
    화면이 영영 안 맞는다.
    """
    from chordapp.models import AnalysisResult, ChordSegment
    from chordapp.service.corrections import CorrectionStore
    from chordapp.theory.chord import Chord
    from chordapp.theory.key import Key

    beats = [float(i) for i in range(24)]
    def bars(changes):
        result = AnalysisResult(
            source="t", duration=24.0, tempo=60.0, key=Key.parse("C"), key_confidence=1.0,
            segments=[ChordSegment(0.0, 24.0, Chord.parse("C"), 1.0, 1.0)],
            beat_times=beats, downbeats=[0.0], beats_per_bar=4, meter_changes=changes,
        )
        return [(b["bar"], b["beats_per_bar"], b["start"]) for b in result.bars()]

    assert bars({})[:4] == [(1, 4, 0.0), (2, 4, 4.0), (3, 4, 8.0), (4, 4, 12.0)]
    # 3마디만 2/4 → 그 뒤 마디가 2박씩 당겨진다
    assert bars({3: 2, 4: 4})[:5] == [
        (1, 4, 0.0), (2, 4, 4.0), (3, 2, 8.0), (4, 4, 10.0), (5, 4, 14.0),
    ]

    store = CorrectionStore(tmp_path / "c.sqlite3")
    store.record_source("test:meter")
    store.set_meter_change("test:meter", 36, 2)
    store.set_meter_change("test:meter", 37, 4)
    assert store.meter_changes("test:meter") == {36: 2, 37: 4}
    store.set_meter_change("test:meter", 36, None)      # 해제
    assert store.meter_changes("test:meter") == {37: 4}


def test_tuplet_splits_a_beat_span_into_equal_parts(tmp_path):
    """잇단음표. 박 격자만으로는 박 사이에 낀 코드가 화면에서 사라진다.

    <기다리다> 38마디 3·4박에 셋잇단음표로 코드가 3개 나온다. 저장은 초 단위라
    원래 됐지만, 화면이 박의 중점 하나로 코드를 골라서 가운데 것이 없어졌다.
    """
    from chordapp.models import AnalysisResult, ChordSegment
    from chordapp.service.corrections import Correction, CorrectionStore, apply_corrections
    from chordapp.theory.chord import Chord
    from chordapp.theory.key import Key

    beats = [float(i) for i in range(8)]                 # 1박 = 1초, 4/4
    third = 2.0 / 3.0
    segments = apply_corrections(
        [ChordSegment(0.0, 8.0, Chord.parse("C"), 1.0, 1.0)],
        [Correction(2.0, 2.0 + third, "Am", created_at=1),
         Correction(2.0 + third, 2.0 + 2 * third, "Dm", created_at=2),
         Correction(2.0 + 2 * third, 4.0, "G7", created_at=3)],
    )

    def slots(tuplets):
        result = AnalysisResult(
            source="t", duration=8.0, tempo=60.0, key=Key.parse("C"), key_confidence=1.0,
            segments=segments, beat_times=beats, downbeats=[0.0, 4.0],
            beats_per_bar=4, tuplets=tuplets,
        )
        return result.bars()[0]

    # 지정 전: 가운데 Dm이 안 보이고, 대신 "숨은 코드가 있다"고 알린다
    plain = slots([])
    assert [s["chord"] for s in plain["slots"]] == ["C", None, "Am", "G7"]
    assert sum(s.get("hidden", 0) for s in plain["slots"]) > 0

    # 3박부터 2박을 3등분하면 셋이 다 보인다
    grouped = slots([(1, 3, 2, 3)])
    assert [s["chord"] for s in grouped["slots"]] == ["C", None, "Am", "Dm", "G7"]
    assert [s["tuplet"] for s in grouped["slots"]] == [False, False, True, True, True]
    assert all(s.get("hidden", 0) == 0 for s in grouped["slots"])

    # 칸 너비의 합이 마디 폭과 같아야 격자가 안 어긋난다 (4박 x unit)
    assert sum(s["weight"] for s in grouped["slots"]) == 4 * grouped["unit"]

    store = CorrectionStore(tmp_path / "c.sqlite3")
    store.record_source("test:tuplet")
    store.set_tuplet("test:tuplet", 38, 3, 2, 3)
    assert store.tuplets("test:tuplet") == [(38, 3, 2, 3)]
    store.set_tuplet("test:tuplet", 38, 3, parts=None)      # 해제
    assert store.tuplets("test:tuplet") == []


def test_key_change_reads_later_bars_in_the_new_key(tmp_path):
    """전조. 곡 전체에 조성 하나만 두면 전조 이후가 통째로 어긋난다.

    <기다리다>는 62~63마디(약 3:31)에서 Am → B♭m으로 반음 올린다. 그 뒤를
    A단조로 읽으면 B♭단조 코드가 `A#m7`로 나오고 로마 숫자도 틀린다.
    """
    from chordapp.models import AnalysisResult, ChordSegment
    from chordapp.service.corrections import CorrectionStore
    from chordapp.theory.chord import Chord
    from chordapp.theory.key import Key

    beats = [float(i) for i in range(8)]
    result = AnalysisResult(
        source="t", duration=8.0, tempo=60.0, key=Key.parse("Am"), key_confidence=1.0,
        segments=[ChordSegment(0.0, 4.0, Chord.parse("Am"), 1.0, 1.0),
                  ChordSegment(4.0, 8.0, Chord.parse("Bbm"), 1.0, 1.0)],
        beat_times=beats, downbeats=[0.0, 4.0], beats_per_bar=4,
    )

    # 지정 전: 2마디를 A단조로 읽어 ♯로 적힌다
    before = result.bars()
    assert before[1]["key"] == "Am"
    assert before[1]["slots"][0]["chord"] == "A#m"

    # 2마디부터 B♭단조
    result.key_changes = {2: Key.parse("Bbm")}
    after = result.bars()
    assert [b["key"] for b in after] == ["Am", "Bbm"]
    assert after[0]["slots"][0]["chord"] == "Am"        # 앞 마디는 그대로
    assert after[1]["slots"][0]["chord"] == "Bbm"       # ♭로 바뀌고
    assert after[1]["slots"][0]["roman"] == "i"         # 로마 숫자도 새 조성 기준
    assert result.key_at_bar(1).name() == "Am"
    assert result.key_at_bar(3).name() == "Bbm"         # 다음 지정 전까지 이어진다

    store = CorrectionStore(tmp_path / "c.sqlite3")
    store.record_source("test:key")
    store.set_key_change("test:key", 63, "Bbm")
    assert store.key_changes("test:key") == {63: "Bbm"}
    store.set_key_change("test:key", 63, None)
    assert store.key_changes("test:key") == {}
