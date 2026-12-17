param([Parameter(Mandatory=$true)][string]$Output,[ValidateSet('technical','formal')][string]$Stage,
      [ValidateRange(1,6)][int]$FirstBlock=1,[switch]$EachTrial)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$folder="$out/$Stage"
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$started=[DateTimeOffset]::Parse((Get-Content -Raw -LiteralPath "$rt/started.txt").Trim())
$until=$started.AddMinutes(43)
$delivery=$started.AddMinutes(50)
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$owner=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try {
    @{token=$owner;pid=$PID;output=$out;purpose="45 UAV risk-priority $Stage"} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if($Stage -eq 'formal' -and !(Test-Path -LiteralPath "$rt/technical_qualified.json")){
        throw 'The three-UAV smoke test has not passed'
    }
    & $py -m "$pkg.risk_lite_trials" freeze $out --stage $Stage --first-block $FirstBlock
    if($LASTEXITCODE){throw 'Could not freeze this experiment'}
    if(!(Test-Path -LiteralPath "$folder/runtime/arm_resources")){
        Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$folder/runtime" -Recurse
        Copy-Item -LiteralPath "$rt/board_binary.txt","$rt/goldens_board.json" -Destination "$folder/runtime"
    }
    $max=if($Stage -eq 'technical'){1}else{2}
    $attempts=if($Stage -eq 'technical'){1}else{2*(7-$FirstBlock)}
    $recent=@()
    while(!(Test-Path -LiteralPath "$folder/runtime/ordered_batch_complete.json")){
        $already=@(Get-ChildItem -LiteralPath "$folder/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count
        if($already -ge $attempts){break}
        if($Stage -eq 'formal') {
            $predicted=if($recent.Count){($recent | Measure-Object -Maximum).Maximum}else{180}
            if([DateTimeOffset]::Now -ge $until -or [DateTimeOffset]::Now.AddSeconds($predicted+120) -gt $delivery){
                "Clock limit after $already/$attempts at $(Get-Date -Format o)" | Add-Content -LiteralPath "$rt/progress.log"
                break
            }
            if($EachTrial -or $already % 2){$max=1}else{$max=2}
        }
        & $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(0 if min(m)>=6*2**30 else 1)'
        if($LASTEXITCODE){throw 'Below 6 GiB physical or commit before AirSim startup'}
        $before=[DateTimeOffset]::Now
        & "$PSScriptRoot/run_large_pool.ps1" -Output $folder -Stage six-gate-risk -VitisBridge `
            -StartupSeconds 90 -MaxNewTrials $max -MemoryFloorGiB 6 -CommitFloorGiB 6
        $seconds=([DateTimeOffset]::Now-$before).TotalSeconds
        $recent=@(($recent+@($seconds)) | Select-Object -Last 2)
        "After $already; elapsed $([math]::Round($seconds,1))s at $(Get-Date -Format o)" | Add-Content -LiteralPath "$rt/progress.log"
        if(@(Get-ChildItem -LiteralPath "$folder/positions" -Filter '*.json').Count -le $already){
            throw 'The batch did not register any new trials'
        }
    }
    & $py -m "$pkg.risk_lite_trials" audit $out --stage $Stage
    if($LASTEXITCODE){throw 'Trial audit failed'}
    if($Stage -eq 'technical'){
        $row=Import-Csv -LiteralPath "$out/analysis/technical/first_attempts.csv"
        if($row.base_miss -ne '0' -or $row.disputed -ne '0' -or $row.unknown -ne 'False' -or $row.base -le 0){
            throw 'Three-UAV bridge, adoption or basic timing failed'
        }
        Copy-Item -LiteralPath "$out/analysis/technical/summary.json" -Destination "$rt/technical_qualified.json"
    }
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $record=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($record.token -eq $owner){
            Remove-Item -LiteralPath "$lock/owner.json"
            [IO.Directory]::Delete($lock)
        }
    }
}
