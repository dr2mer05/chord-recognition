"""레이어 간에 오가는 공용 자료형."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import math

import numpy as np

from .theory.chord import Chord
from .theory.key import Key


# 확신도 등급 경계.
# 합성 음원은 평균 0.83, 실제 상용 녹음은 평균 0.43이 나온다. 이진 표시로는
# 실제 곡이 통째로 "불확실"이 되어 정보가 되지 못하므로 3단계로 나눈다.
# 절대값이 낮은 건 사실이고, 그건 인식기가 1개뿐인 현재 구성의 한계다.
CONFIDENCE_HIGH = 0.60
CONFIDENCE_MID = 0.35

# 칸 경계와 코드 시각이 "같은 지점"으로 볼 여유(초).
# 1e-6은 너무 빡빡하다 — 저장된 시각은 소수 셋째 자리에서 반올림되고 잇단음표
# 경계는 나눗셈에서 오차가 생겨서, 같은 경계인데도 다르게 잡힌다.
# 20ms면 200 BPM(한 박 300ms)에서도 실제 코드 변화와 헷갈릴 여지가 없다.
BOUNDARY_TOLERANCE = 0.02


def confidence_grade(value: float) -> str:
    if value >= CONFIDENCE_HIGH:
        return "high"
    return "mid" if value >= CONFIDENCE_MID else "low"


@dataclass
class ChordSegment:
    start: float
    end: float
    chord: Chord
    confidence: float = 0.0     # 인식기 자체 확신도
    agreement: float = 1.0      # 앙상블 일치도 (1.0 = 전원 동의)
    bar: int = 0
    beat: int = 0

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)

    @property
    def certainty(self) -> float:
        """확신도와 앙상블 일치도 중 낮은 쪽."""
        return min(float(self.confidence), float(self.agreement))

    @property
    def grade(self) -> str:
        return confidence_grade(self.certainty)

    def to_dict(self, prefer_flat: bool = False) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "chord": self.chord.name(prefer_flat),
            "confidence": round(float(self.confidence), 3),
            "agreement": round(float(self.agreement), 3),
            "grade": self.grade,
            "bar": self.bar,
            "beat": self.beat,
        }


@dataclass
class AnalysisResult:
    source: str                  # 사람이 읽는 이름
    duration: float
    tempo: float
    key: Key
    key_confidence: float
    segments: List[ChordSegment]
    beat_times: List[float] = field(default_factory=list)
    downbeats: List[float] = field(default_factory=list)
    beats_per_bar: int = 4
    # 마디별 박자표 변경. {마디번호: 박수}이고 **그 마디부터 다음 지정 전까지**
    # 적용된다(악보의 박자표와 같은 규칙). 곡 중간에 한 마디만 2/4로 빠지는
    # 경우가 실제로 있는데, 곡 전체에 값 하나만 두면 그 뒤 마디가 전부 밀린다.
    meter_changes: Dict[int, int] = field(default_factory=dict)
    # 잇단음표. (마디, 시작 박, 묶을 박 수, 나눌 개수) — (38, 3, 2, 3)이면
    # 38마디 3박부터 2박을 3등분한다. 박 단위 격자만으로는 한 박 안쪽에
    # 경계를 만들 수 없어서, 그 자리의 코드가 화면에서 사라진다.
    tuplets: List[Tuple[int, int, int, int]] = field(default_factory=list)
    # 전조. {마디번호: 조성}이고 **그 마디부터 다음 지정 전까지** 적용된다.
    # 곡 전체에 조성 하나만 두면 전조 이후 로마 숫자·대체 코드·♭♯ 표기가
    # 모두 어긋난다(B♭단조를 A단조로 읽어 `Bbm7`이 `A#m7`로 나온다).
    key_changes: Dict[int, Key] = field(default_factory=dict)
    recognizers: List[str] = field(default_factory=list)
    origin: str = "audio"        # audio | database | cache
    cached: bool = False
    warnings: List[str] = field(default_factory=list)
    # 교정을 붙이는 안정적인 키 ("youtube:<id>" / "file:<해시>").
    # 표시 이름(source)은 바뀔 수 있으므로 그걸 키로 쓰면 안 된다.
    source_key: str = ""
    audio_path: str = ""         # 벤치마크에서 재분석할 때 필요
    corrected: int = 0           # 사용자가 고친 구간 수

    @property
    def progression(self) -> List[Chord]:
        return [s.chord for s in self.segments if not s.chord.is_no_chord]

    def uncertain_segments(self, threshold: float = 0.6) -> List[int]:
        """LLM 후처리를 붙일 자리. 일치도/확신도가 낮은 구간 인덱스."""
        return [
            i for i, s in enumerate(self.segments)
            if min(s.agreement, s.confidence) < threshold and not s.chord.is_no_chord
        ]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisResult":
        key = Key.parse(data["key"])
        segments = [
            ChordSegment(
                start=s["start"], end=s["end"], chord=Chord.parse(s["chord"]),
                confidence=s.get("confidence", 0.0), agreement=s.get("agreement", 1.0),
                bar=s.get("bar", 0), beat=s.get("beat", 0),
            )
            for s in data.get("segments", [])
        ]
        return cls(
            source=data["source"],
            duration=data["duration"],
            tempo=data["tempo"],
            key=key,
            key_confidence=data.get("key_confidence", 0.0),
            segments=segments,
            beat_times=data.get("beat_times", []),
            downbeats=data.get("downbeats", []),
            beats_per_bar=data.get("beats_per_bar", 4),
            meter_changes={int(k): int(v)
                           for k, v in (data.get("meter_changes") or {}).items()},
            tuplets=[tuple(int(x) for x in t) for t in (data.get("tuplets") or [])],
            key_changes={int(k): Key.parse(v)
                         for k, v in (data.get("key_changes") or {}).items()},
            recognizers=data.get("recognizers", []),
            origin=data.get("origin", "audio"),
            cached=data.get("cached", False),
            warnings=data.get("warnings", []),
            source_key=data.get("source_key", ""),
            audio_path=data.get("audio_path", ""),
            corrected=data.get("corrected", 0),
        )

    def bars(self) -> List[Dict[str, Any]]:
        """구간을 마디 × 박 격자로 펼친다.

        `| C Am |`처럼 코드만 나열하면 Am이 2박인지 3박인지 알 수 없다.
        실제 코드보처럼 박마다 칸을 주고, 앞 박에서 이어지는 칸은 코드 없이
        비워 둔다(화면에서는 `/`). 그러면 `| C / Am / |`로 화성 리듬이 그대로 보인다.
        """
        if not self.segments:
            return []

        grid = self._beat_grid()
        if grid is None:
            return []
        beat_starts, beat_ends, bar_ranges, has_pickup = grid

        out: List[Dict[str, Any]] = []

        # 못갖춘마디는 0번으로 센다. 음악에서 도입부 여린내기는 1마디가 아니다.
        # 이걸 1마디로 세면 이후 마디 번호가 통째로 하나씩 밀려서, 사용자가
        # 아는 "전주 5마디"와 화면이 안 맞는다.
        first_number = 0 if has_pickup else 1
        for index, (lo, hi, beats_per_bar) in enumerate(bar_ranges, start=first_number):
            # 마디가 덜 찼으면 빈 칸으로 메워 격자를 직사각형으로 유지한다.
            # 못갖춘마디는 뒤쪽 박이므로 앞을 비우고(악보와 같은 정렬), 곡 끝에서
            # 잘린 마디는 뒤를 비운다.
            # 전조가 있으면 마디마다 조성이 다르다. 표기(♭/♯)와 로마 숫자가
            # 그 마디의 조성을 따라야 읽을 수 있다.
            local_key = self.key_at_bar(index)
            flat = local_key.prefer_flat

            cells, unit = self._bar_cells(index, lo, hi, beat_starts, beat_ends)

            missing = beats_per_bar - (hi - lo)
            lead = missing if (index == first_number and has_pickup) else 0
            slots: List[Dict[str, Any]] = [
                {"beat": b + 1, "chord": None, "index": None, "weight": unit}
                for b in range(lead)
            ]
            previous: Optional[int] = None

            for position, (start, end, weight, is_tuplet) in enumerate(cells, start=lead):
                seg_index = self._segment_at((start + end) / 2)
                # 이 칸 안에서 코드가 또 바뀌는가. 칸은 중점 하나로 코드를 고르므로
                # 그 사이에 낀 코드는 화면에서 사라진다 — 최소한 표시는 남긴다.
                hidden = sum(
                    1 for seg in self.segments
                    if start + BOUNDARY_TOLERANCE < seg.start < end - BOUNDARY_TOLERANCE
                )
                if seg_index is None:
                    slots.append({"beat": position + 1, "chord": None, "index": None,
                                  "weight": weight, "tuplet": is_tuplet,
                                  "start": round(start, 3), "end": round(end, 3)})
                    continue

                seg = self.segments[seg_index]
                is_new = seg_index != previous
                previous = seg_index
                slots.append({
                    "beat": position + 1,
                    "index": seg_index,          # segments/analysis 배열과 연결하는 키
                    # chord가 None이면 앞 박에서 이어지는 칸 (화면에서 '/')
                    "chord": seg.chord.name(flat) if is_new else None,
                    "roman": local_key.roman(seg.chord) if is_new else None,
                    "grade": seg.grade,
                    # 이 마디보다 앞에서 시작한 코드인지
                    "held": bool(is_new and seg.start < start - 1e-6),
                    # 칸의 시간 범위 = **실제 비트 경계**. 이걸 마디 길이의 균등
                    # 분할로 계산하면 안 된다 — 첫 마디를 0까지 당기면 그 마디만
                    # 길어져서 칸이 실제 박에서 밀리고, 그 자리에서 코드를 나누면
                    # 경계가 박에 안 맞는 곳에 생긴다.
                    "start": round(start, 3),
                    "end": round(end, 3),
                    # 이 칸에 새 코드를 넣으면 원래 코드가 끝나던 데까지 적용된다
                    "segment_end": round(seg.end, 3),
                    # 칸 너비. 잇단음표가 섞이면 칸이 균등하지 않다.
                    "weight": weight,
                    "tuplet": is_tuplet,
                    # 이 칸 안에 표시 못 한 코드가 몇 개 있는가
                    "hidden": hidden,
                })

            for _ in range(beats_per_bar - (hi - lo) - lead):
                slots.append({"beat": len(slots) + 1, "chord": None,
                              "index": None, "weight": unit})

            if any(slot["index"] is not None for slot in slots):
                out.append({
                    "bar": index,
                    "start": round(float(beat_starts[lo]), 3),
                    "end": round(float(beat_ends[hi - 1]), 3),
                    "beats_per_bar": beats_per_bar,
                    "key": local_key.name(),
                    "unit": unit,          # 일반 박 한 칸의 너비
                    "slots": slots,
                })
        return out

    def key_at_bar(self, number: int) -> Key:
        """그 마디에서 유효한 조성. 지정이 없으면 곡 전체 조성."""
        marks = [b for b in self.key_changes if b <= number]
        return self.key_changes[max(marks)] if marks else self.key

    def key_at(self, moment: float) -> Key:
        """그 시각에서 유효한 조성. 구간별 대체 코드 제안에 쓴다."""
        if not self.key_changes:
            return self.key
        for bar in self.bars():
            if bar["start"] <= moment < bar["end"]:
                return self.key_at_bar(bar["bar"])
        return self.key_at_bar(self.bars()[-1]["bar"]) if self.bars() else self.key

    def _bar_cells(self, number, lo, hi, beat_starts, beat_ends):
        """마디를 칸으로 쪼갠다. 잇단음표 구간은 박 대신 등분 단위로 나눈다.

        칸 너비는 균등하지 않다. 일반 박은 `unit`, 잇단음표 한 칸은
        `unit * 묶은박수 / 등분수`를 준다. 그러면 3연음 세 칸의 합이 정확히
        두 박 폭이 된다(4/4에서 3fr 3fr 2fr 2fr 2fr → 합 12 = 4박 × 3).
        """
        available = hi - lo
        groups = []
        for bar, beat, span, parts in self.tuplets:
            if bar != number or parts < 2 or span < 1 or beat < 1:
                continue
            if beat - 1 + span > available:      # 마디를 넘어가면 무시
                continue
            groups.append((beat - 1, span, parts))
        groups.sort()

        unit = 1
        for _, _, parts in groups:
            unit = math.lcm(unit, parts)

        cells = []
        offset = 0
        while offset < available:
            group = next((g for g in groups if g[0] == offset), None)
            if group is None:
                i = lo + offset
                cells.append((float(beat_starts[i]), float(beat_ends[i]), unit, False))
                offset += 1
                continue
            _, span, parts = group
            begin = float(beat_starts[lo + offset])
            finish = float(beat_ends[lo + offset + span - 1])
            step = (finish - begin) / parts
            width = unit * span // parts
            for k in range(parts):
                cells.append((begin + step * k, begin + step * (k + 1), width, True))
            offset += span
        return cells, unit

    def _beat_grid(self):
        """비트 경계와 마디별 비트 인덱스 범위.

        마디를 시간으로 균등 분할하지 않고 **검출된 비트 위에서** 만든다.
        분할 방식은 마디 길이가 조금만 달라져도 칸이 박에서 밀린다.
        """
        bpb = max(int(self.beats_per_bar), 1)
        end = max(self.duration, self.segments[-1].end if self.segments else 0.0)

        beats = np.asarray(self.beat_times, dtype=float)
        if beats.size < 2:
            beats = self._synthetic_beats(bpb, end)
        if beats.size < 2:
            return None

        # 각 비트의 [시작, 끝). 첫 비트는 곡 시작까지 앞으로 늘려 도입부를 덮는다.
        starts = beats.copy()
        starts[0] = min(starts[0], 0.0)
        ends = np.append(beats[1:], max(end, beats[-1] + float(np.median(np.diff(beats)))))

        # 다운비트를 비트 인덱스로
        if self.downbeats:
            first = int(np.argmin(np.abs(beats - self.downbeats[0])))
        else:
            first = 0
        has_pickup = first > 0

        # 마디마다 자기 박수를 들고 간다. 곡 중간에 박자가 바뀌면 그 뒤로
        # 마디 경계가 통째로 달라지므로, 고정 보폭으로 자를 수 없다.
        marks = sorted(self.meter_changes)
        def meter_at(number: int) -> int:
            applicable = [m for m in marks if m <= number]
            return max(int(self.meter_changes[applicable[-1]]), 1) if applicable else bpb

        ranges: List[Tuple[int, int, int]] = []
        if has_pickup:
            ranges.append((0, first, meter_at(1)))
        lo, number = first, 1
        while lo < len(beats):
            width = meter_at(number)
            hi = min(lo + width, len(beats))
            ranges.append((lo, hi, width))
            lo, number = hi, number + 1
        return starts, ends, ranges, has_pickup

    def _synthetic_beats(self, bpb: int, end: float) -> np.ndarray:
        """비트 목록이 없을 때 쓰는 균등 격자.

        DB에서 온 결과나 손으로 만든 결과에는 비트 시각이 없다. 이때만 마디를
        균등 분할한다 — 검출된 비트가 있으면 **절대** 이 경로로 오면 안 된다.
        """
        if len(self.downbeats) >= 2:
            step = (self.downbeats[1] - self.downbeats[0]) / bpb
            first = self.downbeats[0]
        elif self.tempo > 0:
            step = 60.0 / self.tempo
            first = self.downbeats[0] if self.downbeats else 0.0
        else:
            return np.empty(0)
        if step <= 0 or end <= first:
            return np.empty(0)
        count = int(np.ceil((end - first) / step)) + 1
        return first + step * np.arange(count)

    def _segment_at(self, moment: float) -> Optional[int]:
        for i, seg in enumerate(self.segments):
            if seg.start - 1e-6 <= moment < seg.end + 1e-6:
                return i
        return None

    def to_dict(self) -> Dict[str, Any]:
        flat = self.key.prefer_flat
        return {
            "source": self.source,
            "source_key": self.source_key,
            "audio_path": self.audio_path,
            "corrected": self.corrected,
            "duration": round(self.duration, 3),
            "tempo": round(self.tempo, 2),
            "key": self.key.name(),
            "key_confidence": round(self.key_confidence, 3),
            "beats_per_bar": self.beats_per_bar,
            "meter_changes": {str(k): v for k, v in sorted(self.meter_changes.items())},
            "tuplets": [list(t) for t in sorted(self.tuplets)],
            "key_changes": {str(b): k.name() for b, k in sorted(self.key_changes.items())},
            "beat_times": [round(t, 3) for t in self.beat_times],
            "downbeats": [round(t, 3) for t in self.downbeats],
            "segments": [s.to_dict(flat) for s in self.segments],
            "bars": self.bars(),
            "recognizers": self.recognizers,
            "origin": self.origin,
            "cached": self.cached,
            "warnings": self.warnings,
        }
