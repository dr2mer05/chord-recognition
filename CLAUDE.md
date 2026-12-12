# chord-app — 코드 인식 & 대체 코드 추천

유튜브 링크로 곡을 받아 비트·조성·코드를 인식하고, 화성학 규칙으로 대체 코드를
제안한다. 사용자가 틀린 코드를 고치면 그게 곧 실제 녹음 기준의 정답 데이터가 된다.

## 실행

**반드시 `.venv`의 파이썬(3.11)을 쓴다.** 비트 추적기(beat_this)가 3.10 이상을
요구해서 시스템 파이썬(3.9)으로는 정확도가 떨어진다. yt-dlp도 `.venv` 안의 것을
쓴다 — PATH에 잡히는 3.9 쪽 yt-dlp는 업데이트가 끊겨 유튜브에서 막힌다.
유튜브 추출이 깨지면 먼저 `.venv\Scripts\python.exe -m pip install -U yt-dlp yt-dlp-ejs`.
작업 스케줄러 "chordapp yt-dlp 업데이트"가 매주 월 04:17·로그인 때 이걸 자동으로
한다 (`scripts/update_ytdlp.ps1`, 로그 `data\ytdlp-update.log`).

```bash
cd "C:\Users\dr2me\OneDrive\바탕 화면\claude\chord-app"
.\.venv\Scripts\python.exe -m pytest tests -q      # 테스트
.\.venv\Scripts\python.exe -m chordapp eval        # 코드 인식 벤치마크
.\.venv\Scripts\python.exe -m chordapp beateval    # 비트 인식 벤치마크
.\.venv\Scripts\python.exe -m chordapp serve --lan # 서버 (다른 기기 접속 허용)
```

서버는 **로그인할 때 자동으로 뜬다** — 시작프로그램 폴더의 `chordapp 서버.lnk`.
죽으면 5초 뒤 스스로 다시 시작한다. 이미 떠 있는지 먼저 확인하고, 중복 기동하지 말 것.

**재시작은 `scripts\restart_server.ps1`로만 한다.** `--reload`라 작업 프로세스
(spawn_main)가 따로 있고, 부모만 죽이면 고아가 되어 포트 8000을 계속 쥔다.
그러면 새 서버는 못 뜨고 요청은 옛 코드가 받는다 (500, "재시작이 안 먹힘").
처리 못 한 서버 예외는 `data\server-error.log`에 traceback이 남는다.

## 사용 환경 (중요)

사용자는 **태블릿에서 Remote Control로** 이 세션을 쓴다. 컴퓨터는 다른 사람이
조작하며 세션을 여는 것 외에 복잡한 작업을 부탁할 수 없다. 그러므로:

- 컴퓨터 앞에서 해야 하는 절차를 해결책으로 제시하지 말 것. 가능하면 직접 처리한다.
- 사이트 접속은 Tailscale 주소 `http://100.114.231.68:8000`
  (이름: `desktop-14e5pc7.tail9a4d0c.ts.net`). 네트워크가 바뀌어도 그대로다.
- 화면(HTML/CSS/JS)만 고쳤으면 재시작이 필요 없다. 새로고침만 안내한다.

## 사용자 데이터를 시험에 쓰지 말 것

교정·변박·잇단음표는 사용자가 손으로 쌓은 정답 데이터다. 실제 곡(특히
`youtube:WD_xSuvyBQ4` 윤하 <기다리다>)에 시험용 값을 쓰면 안 된다.
**한 번 실수로 사용자 교정을 덮어썼다가 지운 적이 있다.** 검증은 임시 DB나
`test:` 접두 키로 한다. 확인이 끝나면 반드시 원복한다.

## 설계에서 되돌리면 안 되는 것들

- **마디 칸은 실제 비트 위에 만든다.** 마디 길이를 균등 분할하면 첫 마디가
  0초까지 당겨지며 혼자 길어져 칸이 박에서 밀린다. 그러면 중간 박에서 코드를
  나눌 수 없다. → `AnalysisResult._beat_grid()`
- **교정은 만든 순서대로 적용한다.** 위치(start) 순으로 적용하고 이미 교정된
  조각을 건너뛰게 하면, 한 마디의 2박을 고친 뒤 3·4박을 영영 못 고친다.
  → `apply_corrections()`
- **코드 인식 결과를 비트로 되먹이지 않는다.** 비트가 코드 인식의 입력이므로
  순환한다. 실제로 잘 맞던 곡의 마디 시작을 두 박 옮겨 놓았다.
- **텐션은 품질 이름에 넣지 않는다.** 조합이 폭발하고, 목록에 없는 표기가
  조용히 버려진다. 기본 품질 + 텐션 집합으로 분리돼 있다. → `theory/chord.py`
- **구성음은 `chord.intervals()`로 얻는다.** `QUALITY_INTERVALS[chord.quality]`는
  텐션이 빠진다.
- **분석 로직을 바꾸면 `ANALYSIS_VERSION`을 올린다.** 캐시 키에 들어간다.
  안 올리면 고쳐도 옛 결과가 계속 나온다. → `analysis/constants.py`

## 과적합 주의

사용자가 명시적으로 경계했다. 한 곡에서 문제가 보일 때마다 알고리즘을 고치면
그 곡에만 맞는다. 비트 관련 변경은 `beateval`(16곡, 62~160 BPM, 3/4·4/4·6/8)로
전후를 재고, 개선이 없으면 되돌린다. 실제로 템포 사전확률 변경과 코드 기반
위상 보정이 이 검사에서 탈락해 제거됐다.

## 현재 상태

- 테스트 197개 통과
- 합성 벤치마크: root/triad/seventh/tension 모두 99.6%
- 비트: F-measure 99%, 템포 배수 오류 0/16, 다운비트 F 89%
- 남은 실패 2건은 합성 음원 자체의 결함(정답이 음향적으로 구별 불가)이라
  일부러 맞추지 않는다

## 저장소

Private: https://github.com/dr2mer05/chord-recognition
`.env`(YOUTUBE_API_KEY 포함)·`data/`·`*.wav`·`.venv`는 커밋하지 않는다.
푸시 전에 스테이징 목록과 `AIza` 문자열을 확인한다.
