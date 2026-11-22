"""외부 평가 입력은 자동 예측이 아니라 별도의 시간 주석을 사용한다."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from scripts import eval_guitarset


def test_guitarset_evaluator_uses_external_beats_and_downbeats(tmp_path, monkeypatch):
    filename = '00_test_mic.wav'
    sf.write(tmp_path / filename, np.zeros(24000), 8000)
    (tmp_path / 'selection.json').write_text(json.dumps({'files': [filename], 'description': 'fixture'}))
    beats = [{'time': t, 'value': {'position': 1 if t in (0, 2) else 2}} for t in (0, 1, 2)]
    doc = {'annotations': [{'namespace': 'beat_position', 'data': beats},
                           {'namespace': 'tempo', 'data': [{'value': 60}]}]}
    (tmp_path / '00_test.jams').write_text(json.dumps(doc))
    monkeypatch.setattr(eval_guitarset, 'extract_features', lambda path, tracker: SimpleNamespace(
        beat_times=np.array([0., 1., 2.]), downbeat_indices=np.array([0, 2]), tempo=60))
    result = eval_guitarset.evaluate(tmp_path, 'librosa')
    assert result['reference_meter_provided'] is False
    assert result['summary']['beat_f_macro'] == 1
    assert result['summary']['downbeat_f_macro'] == 1
    assert len(result['tracks'][0]['audio_sha256']) == 64
    assert len(result['tracks'][0]['annotation_sha256']) == 64
    beats[1]['time'] = 4
    (tmp_path / '00_test.jams').write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        eval_guitarset.evaluate(tmp_path, 'librosa')
