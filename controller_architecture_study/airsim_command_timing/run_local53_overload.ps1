param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][ValidateSet('flight-main','flight-fixed','flight-supplement','device-main','device-boundary')][string]$Stage)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$out;purpose="Model 19 local frequency $Stage"} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if($Stage -like 'device-*'){
        $occupied=$false
        for($attempt=0;$attempt -lt 8;$attempt++){
            $occupied=netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'
            if(!$occupied){break}
            Start-Sleep -Milliseconds 500
        }
        if($occupied){throw 'AirSim port occupied'}
        $part=if($Stage -eq 'device-main'){'device_main'}else{'device_boundary'}
        $resume=Test-Path -LiteralPath "$out/$part/board_path.txt"
        & "$PSScriptRoot/run_capacity_study.ps1" -Output "$out/$part" -BindAddress 192.168.125.1 -RouteBScheduler -ResumeExisting:$resume
        return
    }
    $frozen=Get-Content -Raw -LiteralPath "$out/analysis/flight_freeze.json" | ConvertFrom-Json
    if(!(Test-Path -LiteralPath "$out/analysis/device_freeze.csv")){throw 'Device request lists have not been frozen'}
    $range=switch($Stage){'flight-main'{1..12} 'flight-fixed'{13..18} 'flight-supplement'{17}}
    foreach($n in $range) {
        $slot=Join-Path $out ('slot_{0:d2}' -f $n)
        $expected=$frozen.rows[$n-1].sha256
        if((Get-FileHash -LiteralPath "$slot/gate3_freeze.json").Hash -ne $expected){throw "Changed frozen flight $n"}
        if($Stage -eq 'flight-supplement'){
            $initial=Get-Content -LiteralPath "$slot/positions/local53_17.json" -Raw | ConvertFrom-Json
            if($initial.state -ne 'started' -or (Test-Path -LiteralPath "$slot/local53_17/result.json")){
                throw 'Slot 17 was not interrupted before result capture'
            }
            $copy=Join-Path $out 'supplement_slot_17'
            if(!(Test-Path -LiteralPath "$copy/gate3_freeze.json")){
                New-Item -ItemType Directory -Force -Path "$copy/runtime" | Out-Null
                Copy-Item -LiteralPath "$slot/gate3_freeze.json","$slot/sim_model16.json" -Destination $copy
                Copy-Item -Recurse -LiteralPath "$slot/profile" -Destination $copy
            }
            $slot=$copy
        }
        if(@(Get-ChildItem -LiteralPath "$slot/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count){continue}
        $memoryOkay=$false
        for($retry=0;$retry -lt 8;$retry++){
            $memory=& $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(0 if min(m)>=6*2**30 else 1)'
            "$(Get-Date -Format o) $Stage slot $n $memory" | Add-Content -LiteralPath "$rt/memory.log"
            if($LASTEXITCODE -eq 0){$memoryOkay=$true; break}
            Start-Sleep -Seconds 5
        }
        if(!$memoryOkay){throw 'Below 6 GiB physical or commit before AirSim startup. Frozen unstarted slots preserved.'}
        if(!(Test-Path -LiteralPath "$slot/runtime/arm_resources")){
            Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$slot/runtime" -Recurse
            Copy-Item -LiteralPath "$rt/board_binary.txt","$rt/goldens_board.json" -Destination "$slot/runtime"
        }
        $before=[DateTimeOffset]::Now
        "Start $Stage $n at $($before.ToString('o'))" | Add-Content -LiteralPath "$rt/progress.log"
        try {
            & "$PSScriptRoot/run_large_pool.ps1" -Output $slot -Stage six-gate-risk -StartupSeconds 90 -MaxNewTrials 1 -MemoryFloorGiB 6 -CommitFloorGiB 6
        } catch {
            $stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
            $_ | Out-String | Set-Content -LiteralPath "$slot/runtime/launcher_error_$stamp.txt"
            if(!@(Get-ChildItem -LiteralPath "$slot/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count){throw}
        }
        "End $Stage $n after $([math]::Round(([DateTimeOffset]::Now-$before).TotalSeconds,1))s at $(Get-Date -Format o)" | Add-Content -LiteralPath "$rt/progress.log"
    }
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $record=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($record.token -eq $token){
            Remove-Item -LiteralPath "$lock/owner.json"
            [IO.Directory]::Delete($lock)
        }
    }
}
