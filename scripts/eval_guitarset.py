"""공개 GuitarSet 기타 녹음의 참고 평가. 사용자 검수 공식 평가셋이 아니다.

입력: selection.json의 files, 각 *_mic.wav와 대응 *.jams. 음원은 저장소에 넣지 않는다.
실행: python -m scripts.eval_guitarset --dir work/guitarset-external --tracker librosa --out work/guitarset-external/librosa.json
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import soundfile as sf

from chordapp.analysis.audio import extract_features
from chordapp.analysis.beat_tracker import LibrosaPLPTracker, BeatThisTracker
from chordapp.analysis import audio as audio_module, beat_tracker as beat_tracker_module
from chordapp import evaluation as evaluation_module
from chordapp.evaluation import beat_f_measure, bar_interval_f_measure, tempo_error


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluate(directory: Path, tracker_name: str, checkpoint: str | None = None):
    selection = json.loads((directory / 'selection.json').read_text())
    files = selection['files']
    if not files or len(files) != len(set(files)):
        raise ValueError('평가 파일 목록이 비었거나 중복됩니다.')
    rows = []
    tracker = (None if tracker_name == 'librosa' else LibrosaPLPTracker() if tracker_name == 'plp'
               else BeatThisTracker(device='cpu', postprocess='model', checkpoint_path=checkpoint or 'final0'))
    for name in files:
        if Path(name).name != name or not name.endswith('_mic.wav'):
            raise ValueError('평가 대상 파일명이 올바르지 않습니다.')
        audio = directory / name
        annotation = directory / (name[:-8] + '.jams')
        doc = json.loads(annotation.read_text())
        beats = next(item['data'] for item in doc['annotations'] if item['namespace'] == 'beat_position')
        tempo = next(item['data'][0]['value'] for item in doc['annotations'] if item['namespace'] == 'tempo')
        reference_beats = [float(item['time']) for item in beats]
        reference_downbeats = [float(item['time']) for item in beats if item['value']['position'] == 1]
        if (len(reference_beats) < 2 or len(reference_downbeats) < 2
                or not np.isfinite(reference_beats).all() or np.any(np.diff(reference_beats) <= 0)):
            raise ValueError(f'{name}: 비트 주석이 유효하지 않습니다.')
        duration = sf.info(audio).duration
        if reference_beats[0] < 0 or reference_beats[-1] > duration + .1:
            raise ValueError(f'{name}: 비트 주석이 음원 범위를 벗어납니다.')
        started = time.perf_counter()
        features = extract_features(str(audio), tracker=tracker)
        if tracker is not None and (features.beat_tracker_fallback or features.beat_source != tracker.name):
            raise RuntimeError(f'{name}: 후보 추적기 실행 실패 ({features.beat_tracker_fallback}, {features.beat_source})')
        estimated_beats = np.asarray(features.beat_times, dtype=float)
        indices = np.asarray(features.downbeat_indices, dtype=int)
        estimated_downbeats = estimated_beats[indices[(indices >= 0) & (indices < len(estimated_beats))]]
        estimate_bpm = float(features.tempo)
        rows.append({'track': name, 'audio_sha256': sha256(audio), 'annotation_sha256': sha256(annotation),
                     'reference_bpm': tempo, 'estimate_bpm': estimate_bpm,
                     'runtime_seconds': round(time.perf_counter() - started, 3),
                     'tempo': tempo_error(float(tempo), estimate_bpm),
                     'beats': beat_f_measure(reference_beats, estimated_beats),
                     'downbeats': beat_f_measure(reference_downbeats, estimated_downbeats),
                     'bars': bar_interval_f_measure(reference_downbeats, estimated_downbeats)})
        print(f"{name}: beats={rows[-1]['beats']['f']:.3f} downbeats={rows[-1]['downbeats']['f']:.3f}", flush=True)
    def mean(key):
        return float(np.mean([r[key]['f'] for r in rows]))
    return {'dataset': 'GuitarSet external reference (not user-verified official set)',
            'source': 'https://zenodo.org/records/3371780', 'license': 'CC BY 4.0',
            'selection': selection['description'], 'tracker': tracker_name,
            'training_overlap_warning': 'Beat This 학습 데이터에 GuitarSet이 포함되어 독립 검증이 아님' if tracker_name == 'beat-this' else None,
            'checkpoint_sha256': sha256(Path(checkpoint)) if checkpoint else None,
            'tolerance_seconds': .07, 'reference_meter_provided': False,
            'environment': {'python': platform.python_version(), 'numpy': version('numpy'),
                            'librosa': version('librosa'), 'scipy': version('scipy'),
                            'frontend_sha256': sha256(Path(audio_module.__file__)),
                            'tracker_sha256': sha256(Path(beat_tracker_module.__file__)),
                            'metrics_sha256': sha256(Path(evaluation_module.__file__)),
                            'evaluation_script_sha256': sha256(Path(__file__)),
                            'selection_sha256': sha256(directory / 'selection.json')},
            'summary': {'tracks': len(rows), 'beat_f_macro': mean('beats'),
                        'downbeat_f_macro': mean('downbeats'), 'bar_f_macro': mean('bars'),
                        'tempo_multiple_errors': sum(r['tempo']['octave'] for r in rows)}, 'tracks': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', required=True, type=Path)
    parser.add_argument('--tracker', choices=('librosa', 'plp', 'beat-this'), required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.dir, args.tracker, args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
