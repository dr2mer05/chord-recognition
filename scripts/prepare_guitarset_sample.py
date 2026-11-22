"""Download only the pinned external GuitarSet sample; requires optional remotezip."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', required=True, type=Path)
    parser.add_argument('--selection', type=Path,
                        default=Path('docs/evaluations/2026-11-22-guitarset-selection.json'))
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    files = selection['files']
    if not files or len(files) != len(set(files)) or any(
            Path(name).name != name or not name.endswith('_mic.wav') for name in files):
        raise ValueError('평가 파일명이 올바르지 않습니다.')
    from remotezip import RemoteZip  # optional acquisition-only dependency
    args.dir.mkdir(parents=True, exist_ok=True)
    base = 'https://zenodo.org/records/3371780/files/'
    with RemoteZip(base + 'audio_mono-mic.zip?download=1') as audio_zip, \
         RemoteZip(base + 'annotation.zip?download=1') as annotations_zip:
        for name in files:
            audio = args.dir / name
            annotation = args.dir / (name[:-8] + '.jams')
            if not audio.exists():
                audio.write_bytes(audio_zip.read(name))
            if not annotation.exists():
                annotation.write_bytes(annotations_zip.read(annotation.name))
            print(name, flush=True)
    (args.dir / 'selection.json').write_bytes(args.selection.read_bytes())


if __name__ == '__main__':
    main()
