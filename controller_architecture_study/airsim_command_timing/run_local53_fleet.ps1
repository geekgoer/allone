param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][ValidateSet('swap','swap-restored','technical','technical-restored','fleet','fleet-restored','continuity-technical','continuity-formal','continuity-formal-restored','next2-technical','next2-formal','next2-formal-restored')][string]$Stage,
      [switch]$CoreOnly,
      [ValidateSet(0,48,60)][int]$FleetSize=0,
      [ValidateRange(0,40)][int]$RestoreSlot=0)
$ErrorActionPreference='Stop'
if(($Stage -in @('fleet-restored','continuity-formal-restored','next2-formal-restored')) -ne [bool]$RestoreSlot){throw 'Specify a single restored fleet position'}
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt=Join-Path $out 'runtime'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$out;purpose="Model 19 fleet $Stage"} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    $py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $freezeStage=$Stage -replace '-restored$',''
    $frozen=Get-Content -Raw -LiteralPath "$out/analysis/${freezeStage}_freeze.json" | ConvertFrom-Json
    $deployment=if($freezeStage -eq 'swap'){$rt}else{"$rt/fleet_board"}
    if(!(Test-Path -LiteralPath "$deployment/goldens_board.json")){
        $binary=(Get-Content -Raw -LiteralPath "$deployment/board_binary.txt").Trim()
        if($binary -notmatch '^/home/root/route_b_sched_fleet60_((continuity|next2)_)?[A-Za-z0-9]+/ps_central_admission$'){
            throw 'Unrecognized fleet binary for board golden test'
        }
        $lines=ssh -o BatchMode=yes -o BindAddress=192.168.125.1 -o ConnectTimeout=5 vitis-vm "ssh -o BatchMode=yes axu3egb '$binary --seven-model-goldens /home/root/route_b_sched_seven_RHu4Re/golden'"
        if($LASTEXITCODE){throw 'Seven-model golden verification failed'}
        $lines | Set-Content -LiteralPath "$deployment/goldens_board.json" -Encoding utf8
    }
    foreach($row in $frozen.rows) {
        if($RestoreSlot -and $row.slot -ne $RestoreSlot){continue}
        if($CoreOnly -and $row.arm -eq 'H'){continue}
        if($FleetSize -and $row.n -ne $FleetSize){continue}
        $n=$row.slot
        $name=if($Stage -eq 'swap'){'slot_{0:d2}' -f $n}elseif($Stage -in @('continuity-formal-restored','next2-formal-restored')){
            'supplement/slot_{0:d2}' -f $n
        }elseif($Stage -match '^(continuity|next2)-'){
            '{0}/slot_{1:d2}' -f ($Stage -replace '^(continuity|next2)-',''),$n
        }else{'{0}_{1:d2}' -f $Stage,$n}
        $slot=Join-Path $out $name
        if($Stage -like '*-restored'){
            $first=if($freezeStage -eq 'swap'){Join-Path $out ('slot_{0:d2}' -f $n)}elseif($freezeStage -in @('continuity-formal','next2-formal')){
                Join-Path $out ('formal/slot_{0:d2}' -f $n)
            }else{
                Join-Path $out ('{0}_{1:d2}' -f $freezeStage,$n)
            }
            $original=Join-Path $first $row.id
            if(!(Test-Path -LiteralPath "$original/failure.json")){
                continue
            }
            if($freezeStage -eq 'swap' -and ((Test-Path -LiteralPath "$original/start_clock.json") -or
               !(Select-String -LiteralPath "$original/board.log" -Pattern 'CENTRAL_ADMISSION: stream error' -SimpleMatch))){continue}
            if($freezeStage -in @('fleet','continuity-formal','next2-formal')){
                $failure=(Get-Content -Raw -LiteralPath "$original/failure.json"|ConvertFrom-Json).error
                if((Test-Path -LiteralPath "$original/start_clock.json") -or
                   (Test-Path -LiteralPath "$original/result.json") -or
                   ($failure -notlike 'CalledProcessError(255*' -and
                    $failure -ne "TimeoutError('board did not report the synchronized start')")){
                    throw 'A fleet supplement requires a connection or synchronized-start error before flight'
                }
            }
            if(!(Test-Path -LiteralPath $slot)){
                New-Item -ItemType Directory -Path "$slot/runtime","$slot/profile" -Force | Out-Null
                Copy-Item -LiteralPath "$first/gate3_freeze.json","$first/sim_model16.json" -Destination $slot
                Copy-Item -LiteralPath "$first/profile/profile.json" -Destination "$slot/profile"
            }
        }
        $freezePath="$slot/gate3_freeze.json"
        if((Get-FileHash -LiteralPath $freezePath).Hash -ne $row.sha256){throw "Changed frozen position $name"}
        if(Test-Path -LiteralPath "$slot/positions/$($row.id).json"){continue}
        $memoryOkay=$false
        for($retry=0;$retry -lt 8;$retry++){
            $memory=& $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(0 if min(m)>=6*2**30 else 1)'
            "$(Get-Date -Format o) $name $memory" | Add-Content -LiteralPath "$rt/memory.log"
            if($LASTEXITCODE -eq 0){$memoryOkay=$true; break}
            Start-Sleep -Seconds 5
        }
        if(!$memoryOkay){throw 'Below 6 GiB physical or commit before startup; unstarted positions preserved.'}
        Copy-Item -LiteralPath "$deployment/board_binary.txt","$deployment/goldens_board.json" -Destination "$slot/runtime"
        if(!(Test-Path -LiteralPath "$slot/runtime/arm_resources")){
            Copy-Item -LiteralPath "$deployment/arm_resources" -Destination "$slot/runtime" -Recurse
        }
        $before=[DateTimeOffset]::Now
        "Start $name at $($before.ToString('o'))" | Add-Content -LiteralPath "$rt/progress.log"
        try {
            & "$PSScriptRoot/run_large_pool.ps1" -Output $slot -Stage six-gate-risk -StartupSeconds 90 -MaxNewTrials 1 -MemoryFloorGiB 6 -CommitFloorGiB 6
        } catch {
            $stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
            $_ | Out-String | Set-Content -LiteralPath "$slot/runtime/launcher_error_$stamp.txt"
            if(!(Test-Path -LiteralPath "$slot/positions/$($row.id).json")){throw}
        }
        "End $name after $([math]::Round(([DateTimeOffset]::Now-$before).TotalSeconds,1))s at $(Get-Date -Format o)" | Add-Content -LiteralPath "$rt/progress.log"
        if(Test-Path -LiteralPath "$slot/$($row.id)/board.log"){
            if(Select-String -LiteralPath "$slot/$($row.id)/board.log" -Pattern 'CENTRAL_ADMISSION: stream error' -SimpleMatch){
                throw 'Board could not open its runtime settings. Registered attempts are preserved.'
            }
        }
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
