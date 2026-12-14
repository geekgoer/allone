param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$air='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$qp='D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe'
$hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=5','vitis-vm')
$env:OPENBLAS_NUM_THREADS='1'
$lock='controller_architecture_study/results/route_b_shared_board.lock/owner.json'
$owner=Get-Content -LiteralPath $lock -Raw -Encoding utf8 | ConvertFrom-Json
if($owner.output -ne $out.Replace('\','/')) { throw 'Shared board lock is owned by a different campaign' }
function Confirm-Idle {
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; netstat -anu"'
    if($LASTEXITCODE -or $status -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments|capacity_replay'){throw 'Board unavailable or occupied'}
}
if(Test-Path -LiteralPath "$out/actions/actions.pid") {
    $actionPid=[int](Get-Content -LiteralPath "$out/actions/actions.pid")
    while(Get-Process -Id $actionPid -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 10
    }
}
if(-not (Test-Path -LiteralPath "$out/actions/action_effects.json")){throw 'Action batch has no finished comparison. See its first-run logs.'}
Confirm-Idle
if(-not (Test-Path -LiteralPath "$out/device/model_requests.jsonl")) {
    & $air -m controller_architecture_study.airsim_command_timing.gate_risk_device "$out/device" board
    if($LASTEXITCODE){'Board profiling failed. Use the preserved cost table until new data qualify.'}
}
if(Test-Path -LiteralPath "$out/device/model_requests.jsonl") {
    $saved=$env:PYTHONPATH
    try {
        $env:PYTHONPATH='D:/Python/Lib;D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Lib/site-packages;F:/Airsim/AirSim/PythonClient/.venv/Lib/site-packages'
        & $qp -m controller_architecture_study.airsim_command_timing.gate_risk_device "$out/device" audit
        if($LASTEXITCODE){'Teacher audit dropped out. Use archived timings and preserve device outputs.'}
    } finally { $env:PYTHONPATH=$saved }
}
& $air -m controller_architecture_study.airsim_command_timing.gate_risk_formal $out
if($LASTEXITCODE){throw 'Formal preparation failed'}
$rt="$out/runtime"
if(-not (Test-Path -LiteralPath "$rt/board_binary.txt")) {
    Confirm-Idle
    $build=(Get-Content -LiteralPath "$rt/build_host_path.txt" -Raw).Trim()
    if($build -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$'){throw 'Unexpected build host directory'}
    $install=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_c3_XXXXXX"').Trim()
    if($LASTEXITCODE -or $install -notmatch '^/home/root/route_b_sched_c3_[A-Za-z0-9]+$'){throw 'Invalid board destination'}
    ssh @hop "cd $build/build_resources && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$install/"
    if($LASTEXITCODE){throw 'Board copy failed'}
    "$install/ps_central_admission" | Set-Content -Encoding ascii -LiteralPath "$rt/board_binary.txt"
}
$smoke="$out/fixture"
if(-not (Test-Path -LiteralPath "$smoke/fixture_results.json")) {
    & $air -m controller_architecture_study.airsim_command_timing.gate_risk_trials $smoke
    if($LASTEXITCODE){throw 'Fixture preparation failed'}
    Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$smoke/runtime" -Recurse -Force
    Copy-Item -LiteralPath "$rt/board_binary.txt" -Destination "$smoke/runtime/board_binary.txt"
    if(-not (Test-Path -LiteralPath "$smoke/runtime_fixture.json")) {
        '{"purpose":"real control transport and artificial positive candidates, separate from data used to select actions"}' |
            Set-Content -Encoding utf8 -LiteralPath "$smoke/runtime_fixture.json"
    }
    & (Join-Path $PSScriptRoot 'run_large_pool.ps1') -Output $smoke -Stage six-gate-risk
}
$check=Get-Content -LiteralPath "$smoke/fixture_results.json" -Raw | ConvertFrom-Json -AsHashtable
if(-not ($check.install_mixed.original_preserved -and $check.install_mixed.adopted_edits['3'] -gt 0 -and
         $check.retain_budget.original_preserved -and $check.retain_budget.decisions['budget'] -gt 0 -and
         $check.original.original_preserved)) { throw 'C3 install or retain fixture failed; preserve first runs' }
& (Join-Path $PSScriptRoot 'run_large_pool.ps1') -Output $out -Stage six-gate-risk
