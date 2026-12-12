# yt-dlp와 유튜브 서명 해독 스크립트(yt-dlp-ejs)를 최신으로 올린다.
#
# 유튜브는 추출을 막는 방식을 자주 바꾸고, 옛 yt-dlp는 그때마다
# "The page needs to be reloaded"나 HTTP 403으로 실패한다. 작업 스케줄러가
# 매주 + 로그인할 때 이 스크립트를 돌린다 (작업 이름: "chordapp yt-dlp 업데이트").
#
# 서버의 .venv가 아니라 전용 환경 .venv-ytdlp에 설치한다. .venv에서 올리면
# 공용 라이브러리까지 바뀌어 실행 중인 서버가 500을 낸다. 전용 환경이므로
# 서버 재시작도 필요 없다 (서버는 분석할 때마다 yt-dlp를 새로 띄운다).
# 결과는 data\ytdlp-update.log에 남는다.

$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv-ytdlp"
$python = Join-Path $venv "Scripts\python.exe"
$log = Join-Path $root "data\ytdlp-update.log"

New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

if (-not (Test-Path $python)) {
    & py -3.11 -m venv $venv
}
$out = & $python -m pip install --disable-pip-version-check -q -U "yt-dlp[default]" yt-dlp-ejs 2>&1 | Out-String
$code = $LASTEXITCODE
$version = & $python -m yt_dlp --version 2>$null
Add-Content -Path $log -Encoding utf8 -Value "[$stamp] exit=$code yt-dlp=$version $($out.Trim())"

# 로그가 끝없이 늘지 않게 최근 200줄만 남긴다
$lines = Get-Content $log -Encoding utf8
if ($lines.Count -gt 200) { $lines[-200..-1] | Set-Content $log -Encoding utf8 }
