# chordapp 서버를 완전히 내리고 시작프로그램 바로가기로 하나만 다시 띄운다.
#
# 서버는 --reload로 돌아서 프로세스가 셋이다: 감시 루프(powershell) →
# 리로더(python) → 작업 프로세스(spawn_main). 윈도우에서는 부모를 죽여도
# 작업 프로세스가 고아로 남아 포트 8000을 계속 쥔다. 그러면 새 서버는 포트를
# 못 잡고, 요청은 옛 코드의 고아가 받는다 (실제로 겪었다: 500, 재시작 먹통).
# 그래서 셋 다 찾아서 죽인다.

$root = Split-Path -Parent $PSScriptRoot
$lnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\chordapp 서버.lnk"

Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match 'chordapp serve' -or
    ($_.CommandLine -match 'spawn_main' -and $_.ExecutablePath -match 'python')
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 3

$holder = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($holder) {
    Write-Output "포트 8000을 아직 쥔 프로세스: $($holder.OwningProcess -join ', ')"
    exit 1
}

Start-Process $lnk
for ($i = 0; $i -lt 40; $i++) {
    try {
        Invoke-WebRequest http://127.0.0.1:8000/api/health -UseBasicParsing -TimeoutSec 3 | Out-Null
        Write-Output "서버 올라옴"
        exit 0
    } catch { Start-Sleep -Seconds 3 }
}
Write-Output "서버가 2분 안에 응답하지 않는다"
exit 1
