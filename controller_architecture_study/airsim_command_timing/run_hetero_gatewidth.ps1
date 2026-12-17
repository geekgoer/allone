param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('calibrate','technical','development','middle','narrow','wide','middle_ref')]
      [string[]]$Stages=@('calibrate','technical','development','middle','narrow','wide','middle_ref'),
      [ValidateRange(1,8)][int]$TrialsPerAirSim=4,
      [ValidateRange(4,20)][double]$CommitFloorGiB=6,
      [switch]$VerifyOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$old='controller_architecture_study/results/central_45_base19_risk_segment_20261216_001'
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'

function Invoke-Module($name, $arguments) {
    & $py -u -m "$pkg.$name" @arguments
    if($LASTEXITCODE){throw "$name failed (exit $LASTEXITCODE)"}
}

if($VerifyOnly){
    Invoke-Module hetero_history @('--output',"$out/offline")
    Invoke-Module hetero_geometry @('--output',"$out/offline")
    Invoke-Module hetero_fixed @('--output',"$out/offline")
    Invoke-Module hetero_pressure_replay @('--output',"$out/offline")
    foreach($stage in 'technical','development','middle','narrow','wide','middle_ref'){
        Invoke-Module hetero_trials @($stage,'--out',$out,'--draft')
    }
    Invoke-Module hetero_audit @($out,'--verify')
    & 'D:/anaconda/python.exe' -m "$pkg.hetero_figures" $out --verify
    if($LASTEXITCODE){throw 'Could not regenerate the width figure'}
    $raw=@(foreach($stage in 'technical','development','middle','narrow','wide','middle_ref'){
        if(Test-Path -LiteralPath "$out/$stage"){Get-ChildItem -LiteralPath "$out/$stage" -File -Recurse}
    })
    $raw | Sort-Object FullName | ForEach-Object {
        [pscustomobject]@{relative_path=$_.FullName.Substring($out.Length+1).Replace('\','/');
            bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}
    } | Export-Csv -LiteralPath "$out/raw_sha256.csv" -Encoding utf8
    exit
}

$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$owner=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try {
    @{token=$owner;pid=$PID;output=$out;purpose='heterogeneous fixed / physical gate width HIL'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
    $hop=@('-o','BatchMode=yes','-o','ConnectTimeout=6','-b','192.168.77.1',
        '-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185','vitis-vm')
    $board=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; df -h /; netstat -anu; ls /dev/dpu*"'
    $board | Set-Content -LiteralPath "$rt/board_preflight.log"
    if($LASTEXITCODE -or $board -match 'ps_central_admission|capacity_replay|ps_obligation|pool237_runner|tail_recovery|segment_probe'){
        throw 'Board unavailable or busy'
    }
    if(!(Test-Path -LiteralPath "$rt/board_binary.txt")){
        $build=(Get-Content -Raw -LiteralPath "$rt/build_host_path.txt").Trim()
        $previous=(Get-Content -Raw -LiteralPath "$old/runtime/board_binary.txt").Trim() -replace '/ps_central_admission$',''
        if($build -notmatch '^/tmp/route_b_hetero_[A-Za-z0-9]+$' -or $previous -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+$'){
            throw 'Unexpected source directories'
        }
        $remote=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_hetero_XXXXXX"').Trim()
        if($LASTEXITCODE -or $remote -notmatch '^/home/root/route_b_sched_hetero_[A-Za-z0-9]+$'){throw 'Cannot create a private deployment'}
        $remote | Set-Content -LiteralPath "$rt/board_directory.txt"
        ssh @hop "cd $build/build_final && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission *_arm SHA256SUMS.txt axu3egb:$remote/ && ssh -o BatchMode=yes axu3egb 'cp -r $previous/golden $previous/fixed.json $remote/ && cd $remote && sha256sum -c SHA256SUMS.txt && ./hetero_window_arm && ./fleet24_calendar_arm'" |
            Tee-Object -FilePath "$rt/arm_regressions.log"
        if($LASTEXITCODE){throw 'ARM deployment or tests failed'}
        $binary="$remote/ps_central_admission"
        $goldens=ssh @hop "ssh -o BatchMode=yes axu3egb '$binary --seven-model-goldens $remote/golden'"
        if($LASTEXITCODE){throw 'ARM golden verification failed'}
        $goldens | Set-Content -LiteralPath "$rt/goldens_board.json" -Encoding utf8
        Copy-Item -LiteralPath "$old/runtime/golden" -Destination $rt -Recurse -Force
        Invoke-Module seven_trials @('goldens',$out)
        Copy-Item -LiteralPath "$old/runtime/seven_profile.json" -Destination "$rt/seven_profile.json"
        $binary | Set-Content -LiteralPath "$rt/board_binary.txt" -Encoding ascii
    }
    foreach($stage in $Stages){
        if($stage -eq 'calibrate'){
            if(Test-Path -LiteralPath "$rt/width_calibration.json"){continue}
            $project=(Resolve-Path -LiteralPath 'controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed').Path
            $hash=(Get-FileHash -LiteralPath "$project/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll").Hash
            $wanted=(Get-Content -Raw -LiteralPath 'controller_architecture_study/results/central_bend_severity_20261210_001/plugin_hash.txt').Trim()
            if($hash -ne $wanted){throw 'Unexpected AirSim plugin'}
            $stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
            $log="$rt/calibration_$stamp.log"
            $flag=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/diagnostic_settings.json" -abslog="{1}"' -f $project,$log)
            $sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flag
            try{
                $ready=$null
                $until=(Get-Date).AddSeconds(240)
                while((Get-Date) -lt $until){
                    $ready=netstat -ano -p tcp | Select-String (':41593\s+.*LISTENING\s+{0}\s*$' -f $sim.Id)
                    if($ready){break}
                    if($sim.HasExited){throw 'AirSim calibration exited'}
                    Start-Sleep -Milliseconds 500
                }
                if(!$ready){throw 'AirSim calibration readiness timeout'}
                Invoke-Module hetero_trials @('calibrate','--out',$out,'--engine-log',$log)
            } finally {if(!$sim.HasExited){Stop-Process -InputObject $sim}}
            continue
        }
        $folder="$out/$stage"
        if(!(Test-Path -LiteralPath "$folder/gate3_freeze.json")){
            Invoke-Module hetero_trials @($stage,'--out',$out)
        }
        if(!(Test-Path -LiteralPath "$folder/runtime/arm_resources")){
            Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$folder/runtime" -Recurse
            Copy-Item -LiteralPath "$rt/board_binary.txt","$rt/goldens_board.json" -Destination "$folder/runtime"
        }
        $complete="$folder/runtime/ordered_batch_complete.json"
        while(!(Test-Path -LiteralPath $complete)){
            & "$PSScriptRoot/run_large_pool.ps1" -Output $folder -Stage six-gate-risk -VitisBridge `
                -StartupSeconds 240 -MaxNewTrials $TrialsPerAirSim -MemoryFloorGiB 6 -CommitFloorGiB $CommitFloorGiB
        }
        Invoke-Module hetero_audit @($out)
        if($stage -eq 'technical' -and !(Test-Path -LiteralPath "$rt/technical_qualified.json")){
            throw 'The technical first attempts failed the protected release check'
        }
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
