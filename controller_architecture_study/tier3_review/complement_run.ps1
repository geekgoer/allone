param(
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string[]]$Stages,
    [int]$Limit=0,
    [ValidatePattern('^(_[a-z0-9]+)?$')][string]$Attempt='',
    [switch]$Approximate,
    [switch]$Fallback,
    [ValidatePattern('^[a-z][a-z0-9_]+$')][string]$Only
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$runtime="$root/runtime"
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$editor='E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
$kinds=@($Stages | ForEach-Object { !$Fallback -and $_ -in 'tech','screen','holdout','timing' } | Select-Object -Unique)
if($kinds.Count -ne 1){throw 'Run physical-step and realtime stages separately'}
$step=$kinds[0]
$port=if($step){41595}else{41593}
$project=if($step){'controller_architecture_study/results/central_gate_duration_20261209_001/Blocks_joint18'}else{'controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed'}
$project=(Resolve-Path -LiteralPath $project).Path
$config=@{SettingsVersion=1.2;SimMode='Multirotor';Vehicles=@{Drone2=@{VehicleType='SimpleFlight';X=0;Y=0;Z=0}};ApiServerPort=$port}
$config.LocalHostIp=if($step){'127.0.0.1'}else{'192.168.77.1'}
if($step){$config.ClockType='SteppableClock';$config.ClockSpeed=1}
$run=(Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$log="$runtime/engine_$run.log"
$setting="$runtime/sim_$run.json"
$config | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $setting -Encoding ascii
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='single drone DNN model complementarity'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593|41595)\s+.*LISTENING'){throw 'AirSim busy'}
    $mem=& $py -B -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print([round(x/2**30,2) for x in m]); raise SystemExit(int(min(m)<6*2**30))'
    "$(Get-Date -Format o) $Stages memory $mem" | Add-Content -LiteralPath "$runtime/progress.log"
    if($LASTEXITCODE){throw 'AirSim memory floor before start'}
    $hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
    $binary=(Get-Content "$runtime/board_binary.txt" -Raw).Trim()
    if($binary -notmatch '^/home/root/route_b_sched_tier3_[a-zA-Z0-9]+/ps_central_admission$'){throw 'Unexpected board path'}
    $status=ssh @hop "ssh -o BatchMode=yes axu3egb 'df -h /; ps; test -c /dev/dpu && ! fuser /dev/dpu && sha256sum $binary'"
    $status | Set-Content -LiteralPath "$runtime/preflight_$run.log"
    $expected=(Get-FileHash "$runtime/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
    if($LASTEXITCODE -or "$expected  $binary" -notin $status -or
        $status -match 'pool237_runner|ps_central_admission --|ps_obligation|tail_recovery|capacity_replay'){throw 'Board busy or incorrect identity'}
    if($Stages.Count -eq 1 -and $Stages[0] -eq 'switchcheck'){
        & $py -B -u -m controller_architecture_study.tier3_review.complement_flight switchcheck --out $root --port $port --log $log
        if($LASTEXITCODE){throw 'Switch calibration did not complete'}
        return
    }
    (Get-FileHash "$project/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll").Hash |
        Set-Content -LiteralPath "$runtime/plugin_$run.sha256"
    $flag=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{1}" -abslog="{2}"' -f $project,$setting,$log)
    $sim=Start-Process -PassThru -WindowStyle Hidden -FilePath $editor -ArgumentList $flag
    try {
        $ready=$false
        for($i=0;$i -lt 180;$i++){
            $ready=netstat -ano -p tcp | Select-String (":$port\s+.*LISTENING\s+{0}\s*$" -f $sim.Id)
            if($ready){break}
            if($sim.HasExited){throw 'AirSim exited during startup'}
            Start-Sleep -Milliseconds 500
        }
        if(!$ready){throw 'AirSim readiness timeout'}
        $options=@()
        if($Limit){$options+=@('--limit',$Limit)}
        if($Attempt){$options+=@('--attempt',$Attempt)}
        if($Approximate){$options+='--approximate'}
        if($Fallback){$options+='--fallback'}
        if($Only){$options+=@('--only',$Only)}
        foreach($stage in $Stages){
            & $py -B -u -m controller_architecture_study.tier3_review.complement_flight $stage --out $root --port $port --log $log @options
            if($LASTEXITCODE){throw "Batch exited in $stage. Started runs are preserved."}
        }
    } finally {
        if(!$sim.HasExited){
            Stop-Process -InputObject $sim
            if(!$sim.WaitForExit(10000)){Write-Warning 'Private AirSim has not exited yet'}
        }
    }
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw | ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
