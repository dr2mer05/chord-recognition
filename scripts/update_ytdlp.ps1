# yt-dlp와 유튜브 서명 해독 스크립트(yt-dlp-ejs)를 최신으로 올린다.
#
# 유튜브는 추출을 막는 방식을 자주 바꾸고, 옛 yt-dlp는 그때마다
# "The page needs to be reloaded"나 HTTP 403으로 실패한다. 작업 스케줄러가
# 매주 + 로그인할 때 이 스크립트를 돌린다 (작업 이름: "chordapp yt-dlp 업데이트").
#
# 서버 재시작은 필요 없다. 서버는 분석할 때마다 yt-dlp를 새 프로세스로 띄운다.
# 결과는 data\ytdlp-update.log에 남는다.

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$log = Join-Path $root "data\ytdlp-update.log"

New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$out = & $python -m pip install --disable-pip-version-check -q -U "yt-dlp[default]" yt-dlp-ejs 2>&1 | Out-String
$version = & $python -m yt_dlp --version 2>$null
Add-Content -Path $log -Encoding utf8 -Value "[$stamp] exit=$LASTEXITCODE yt-dlp=$version $($out.Trim())"

# 로그가 끝없이 늘지 않게 최근 200줄만 남긴다
$lines = Get-Content $log -Encoding utf8
if ($lines.Count -gt 200) { $lines[-200..-1] | Set-Content $log -Encoding utf8 }
