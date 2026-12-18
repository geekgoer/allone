param([Parameter(Mandatory=$true)][string]$Output,[ValidateSet('technical','development','diagnostic','confirmation','native')][string]$Stage,
      [switch]$UseFrozen)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$owner=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try {
    @{token=$owner;pid=$PID;output=$out;purpose="Three UAV gate rescue $Stage"} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if($Stage -eq 'native'){
        & $py -m "$pkg.gate_rescue19_capacity" $out --native freeze
        if($LASTEXITCODE){throw 'Cannot freeze device replays'}
        if(!(Test-Path -LiteralPath "$out/native_replay/replay_freeze.json")){return}
        if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
        & "$PSScriptRoot/run_capacity_study.ps1" -Output "$out/native_replay" -BindAddress 192.168.125.1 -RouteBScheduler
        & $py -m "$pkg.gate_rescue19_capacity" $out --native audit
        if($LASTEXITCODE){throw 'Device audit failed'}
        return
    }
    $range=switch($Stage){ technical {1..2} development {3..14} diagnostic {15..16} confirmation {17..22} }
    if($UseFrozen){
        foreach($n in $range){
            $check=Join-Path $out ('slot_{0:d2}/gate3_freeze.json' -f $n)
            if(!(Test-Path -LiteralPath $check)){throw "Frozen slot $n is missing"}
        }
    } else {
        & $py -m "$pkg.gate_rescue19" freeze $out --stage $Stage
        if($LASTEXITCODE){throw 'Cannot freeze schedules'}
    }
    foreach($n in $range) {
        $slot=Join-Path $out ('slot_{0:d2}' -f $n)
        if(!(Test-Path -LiteralPath "$slot/gate3_freeze.json")){continue}
        if(@(Get-ChildItem -LiteralPath "$slot/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count){continue}
        & $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(0 if min(m)>=6*2**30 else 1)'
        if($LASTEXITCODE){throw 'Below 6 GiB physical or commit before AirSim startup'}
        if(!(Test-Path -LiteralPath "$slot/runtime/arm_resources")){
            Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$slot/runtime" -Recurse
            Copy-Item -LiteralPath "$rt/board_binary.txt","$rt/goldens_board.json" -Destination "$slot/runtime"
        }
        $before=[DateTimeOffset]::Now
        "Start $n at $before" | Add-Content -LiteralPath "$rt/progress.log"
        try {
            & "$PSScriptRoot/run_large_pool.ps1" -Output $slot -Stage six-gate-risk -StartupSeconds 90 -MaxNewTrials 1 -MemoryFloorGiB 6 -CommitFloorGiB 6
        } catch {
            $_ | Out-String | Set-Content -LiteralPath "$slot/runtime/launcher_error.txt"
            if(!@(Get-ChildItem -LiteralPath "$slot/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count){throw}
        }
        "End $n after $([math]::Round(([DateTimeOffset]::Now-$before).TotalSeconds,1))s at $(Get-Date -Format o)" | Add-Content -LiteralPath "$rt/progress.log"
    }
    & $py -m "$pkg.gate_rescue19" verify $out
    if($LASTEXITCODE){throw 'Audit failed'}
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $record=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($record.token -eq $owner){
            Remove-Item -LiteralPath "$lock/owner.json"
            [IO.Directory]::Delete($lock)
        }
    }
}
