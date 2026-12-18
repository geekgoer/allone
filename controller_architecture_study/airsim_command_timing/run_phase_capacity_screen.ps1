param([Parameter(Mandatory=$true)][string]$Output,[ValidateRange(0,6)][int]$Attempt=0,
      [ValidateSet('period16','model22','period19')][string]$Combo='period16',
      [ValidateSet('1.595','1.620','1.645')][string]$Width='1.620',
      [ValidateSet(-1,1)][int]$Direction=1,[ValidateRange(0,2)][int]$Rotation=0)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$runtime="$out/runtime"
$pkg='controller_architecture_study.airsim_command_timing'
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$previous='controller_architecture_study/results/central_45_risk_lite_20261217_002/runtime'
$hop=@('-o','BatchMode=yes','-o','ConnectTimeout=6','-b','192.168.125.1','vitis-vm')
& $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(0 if min(m)>=6*2**30 else 1)'
if($LASTEXITCODE){throw 'Below 6 GiB physical or commit before starting AirSim'}
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$owner=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try {
    @{token=$owner;pid=$PID;output=$out;purpose="phase capacity control screen $Attempt"} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
    if(!(Test-Path -LiteralPath "$runtime/board_binary.txt")){
        $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; df -h /; ls /dev/dpu*"'
        $status | Set-Content -LiteralPath "$runtime/board_preflight.log"
        if($LASTEXITCODE -or $status -match 'ps_central_admission|capacity_replay|ps_obligation|pool237_runner|tail_recovery|segment_probe'){
            throw 'Board unavailable or busy'
        }
        $prior=(Get-Content -LiteralPath "$previous/board_binary.txt" -Raw).Trim() -replace '/ps_central_admission$',''
        if($prior -notmatch '^/home/root/route_b_sched_hetero_[A-Za-z0-9]+$'){throw 'Unexpected reference deployment'}
        $remote=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_phasecap_XXXXXX"').Trim()
        if($LASTEXITCODE -or $remote -notmatch '^/home/root/route_b_sched_phasecap_[A-Za-z0-9]+$'){throw 'Cannot allocate private deployment'}
        $binary="$remote/ps_central_admission"
        $sum=ssh @hop "ssh -o BatchMode=yes axu3egb 'cp -p $prior/ps_central_admission $prior/fixed.json $remote/ && sha256sum $binary'"
        $expected=(Get-FileHash -LiteralPath "$previous/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
        if($LASTEXITCODE -or $sum -cnotlike "$expected *"){throw 'Failed to copy the verified binary'}
        $sum | Set-Content -LiteralPath "$runtime/deployed_hash.txt"
        $lines=ssh @hop "ssh -o BatchMode=yes axu3egb '$binary --seven-model-goldens $prior/golden'"
        if($LASTEXITCODE){throw 'Seven-model board golden run failed'}
        $lines | Set-Content -LiteralPath "$runtime/goldens_board.json" -Encoding utf8
        $gold='controller_architecture_study/results/central_45_seven_segment_20261216_001/runtime/golden'
        Copy-Item -LiteralPath "$previous/seven_profile.json","$previous/arm_resources",$gold -Destination $runtime -Recurse
        & $py -m "$pkg.seven_trials" goldens $out
        if($LASTEXITCODE){throw 'Board outputs differ from the frozen seven-model goldens'}
        $binary | Set-Content -LiteralPath "$runtime/board_binary.txt" -Encoding ascii
    }
    if($Attempt -eq 0 -and !(Test-Path -LiteralPath "$runtime/width_calibration.json")){
        '{"inner_m":[1.595,1.62,1.645],"frozen":true,"selection":"predeclared_adjacent_widths_only"}' |
            Set-Content -LiteralPath "$out/offline/width_proposal.json" -Encoding utf8NoBOM
        $project=(Resolve-Path -LiteralPath 'controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed').Path
        $hash=(Get-FileHash -LiteralPath "$project/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll").Hash
        $wanted=(Get-Content -Raw -LiteralPath 'controller_architecture_study/results/central_bend_severity_20261210_001/plugin_hash.txt').Trim()
        if($hash -ne $wanted){throw 'Unexpected AirSim plugin'}
        $log="$runtime/calibration_$(Get-Date -Format yyyyMMdd_HHmmss).log"
        $flag=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/diagnostic_settings.json" -abslog="{1}"' -f $project,$log)
        $sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flag
        try {
            $until=(Get-Date).AddSeconds(90)
            while(!(netstat -ano -p tcp | Select-String (':41593\s+.*LISTENING\s+{0}\s*$' -f $sim.Id))){
                if($sim.HasExited -or (Get-Date) -gt $until){throw 'AirSim calibration did not start'}
                Start-Sleep -Milliseconds 400
            }
            & $py -m "$pkg.hetero_trials" calibrate --out $out --engine-log $log
            if($LASTEXITCODE){throw 'Entity calibration failed'}
        } finally {if(!$sim.HasExited){Stop-Process -InputObject $sim}}
    } elseif($Attempt -gt 0){
        $stage="$out/screen_$Attempt"
        & $py -m "$pkg.phase_capacity_screen" freeze $out --attempt $Attempt --combo $Combo --width $Width --direction $Direction --rotation $Rotation
        if($LASTEXITCODE){throw 'Could not freeze physical screen config'}
        if(!(Test-Path -LiteralPath "$stage/runtime/arm_resources")){
            Copy-Item -LiteralPath "$runtime/arm_resources" -Destination "$stage/runtime" -Recurse
            Copy-Item -LiteralPath "$runtime/board_binary.txt","$runtime/goldens_board.json" -Destination "$stage/runtime"
        }
        & "$PSScriptRoot/run_large_pool.ps1" -Output $stage -Stage six-gate-risk `
            -StartupSeconds 90 -MaxNewTrials 1 -MemoryFloorGiB 6 -CommitFloorGiB 6
        & $py -m "$pkg.phase_capacity_screen" verify $out
        if($LASTEXITCODE){throw 'Screen audit failed'}
    }
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $record=Get-Content -Raw -LiteralPath "$lock/owner.json" | ConvertFrom-Json
        if($record.token -eq $owner){
            Remove-Item -LiteralPath "$lock/owner.json"
            [IO.Directory]::Delete($lock)
        }
    }
}
