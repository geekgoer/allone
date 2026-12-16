param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('setup','models','allocation','confirmation','development','development_dense','development_balanced','formal',
                   'quality','guarded','calibrate','equal','segment_development','segment_development2','segment_formal')][string[]]$Stages=@('models','allocation','confirmation','development','formal'),
      [switch]$DenseNamespace,[switch]$Base19)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=6','vitis-vm')
$scp=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$owner=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
@{token=$owner;pid=$PID;output=$out;purpose='seven-model DPU validation and flight'} |
    ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
try{
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
    $board=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; df -k /; test -e /dev/dpu || ls /sys/class"'
    if($LASTEXITCODE -or $board -match 'ps_central_admission|capacity_replay|ps_obligation|pool237_runner|segment_probe'){throw 'Board occupied'}
    $board | Set-Content -LiteralPath "$rt/board_preflight.log"
    if($DenseNamespace -and !(Test-Path -LiteralPath "$rt/dense_installed.txt")){
        $source=(Get-Content -LiteralPath "$rt/dense_build_host.txt" -Raw).Trim()
        $old=(Get-Content -LiteralPath "$rt/board_binary.txt" -Raw).Trim()
        if($source -notmatch '^/tmp/route_b_seven_[A-Za-z0-9]+$' -or
           $old -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'){
            throw 'Unexpected dense build or existing deployment'
        }
        $prev=$old.Substring(0,$old.LastIndexOf('/'))
        $dest=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_seven_XXXXXX"').Trim()
        if($LASTEXITCODE -or $dest -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+$'){throw 'Fresh dense board path failed'}
        ssh @hop "cd $source/build_final && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$dest/ && ssh -o BatchMode=yes axu3egb 'cp -r $prev/golden $prev/fixed.json $dest/'"
        if($LASTEXITCODE){throw 'Dense arm deployment failed'}
        $goldens=ssh @hop "ssh -o BatchMode=yes axu3egb '$dest/ps_central_admission --seven-model-goldens $dest/golden' 2> $source/goldens.stderr"
        if($LASTEXITCODE){throw 'Dense build golden test failed'}
        $keep=New-Item -ItemType Directory -Path "$rt/pre_dense"
        Copy-Item -LiteralPath "$rt/arm_resources","$rt/goldens_board.json","$rt/board_binary.txt" -Destination $keep.FullName -Recurse
        foreach($name in 'ps_central_admission','SHA256SUMS.txt'){
            Copy-Item -LiteralPath "$rt/arm_dense/$name" -Destination "$rt/arm_resources/$name"
        }
        "$dest/ps_central_admission" | Set-Content -LiteralPath "$rt/board_binary.txt" -Encoding ascii
        $goldens | Set-Content -LiteralPath "$rt/goldens_board.json" -Encoding utf8
        & $py -m "$pkg.seven_trials" goldens $out
        if($LASTEXITCODE){throw 'Dense build golden mismatch'}
        $dest | Set-Content -LiteralPath "$rt/flight_spec_installed.txt" -Encoding ascii
        $dest | Set-Content -LiteralPath "$rt/dense_installed.txt" -Encoding ascii
    }
    if(!(Test-Path -LiteralPath "$rt/board_binary.txt")){
        $hostDir=(Get-Content -LiteralPath "$rt/build_host_path.txt" -Raw).Trim()
        if($hostDir -notmatch '^/tmp/route_b_seven_[A-Za-z0-9]+$'){throw 'Unexpected Vitis directory'}
        $remote=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_seven_XXXXXX"').Trim()
        if($LASTEXITCODE -or $remote -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+$'){throw 'Unexpected board directory'}
        scp @scp -r "$rt/golden" "vitis-vm:${hostDir}/"
        if($LASTEXITCODE){throw 'Golden upload failed'}
        ssh @hop "cd $hostDir/build_final && sha256sum -c SHA256SUMS.txt && scp -rp -o BatchMode=yes ps_central_admission ../golden ../build_replay/capacity_replay axu3egb:$remote/"
        if($LASTEXITCODE){throw 'Board deployment failed'}
        "$remote/ps_central_admission" | Set-Content -LiteralPath "$rt/board_binary.txt" -Encoding ascii
    }
    $binary=(Get-Content -LiteralPath "$rt/board_binary.txt" -Raw).Trim()
    if($binary -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'){throw 'Unexpected running binary'}
    $remote=$binary.Substring(0,$binary.LastIndexOf('/'))
    $hostDir=(Get-Content -LiteralPath "$rt/build_host_path.txt" -Raw).Trim()
    if($hostDir -notmatch '^/tmp/route_b_seven_[A-Za-z0-9]+$'){throw 'Unexpected Vitis directory'}
    if(!(Test-Path -LiteralPath "$rt/flight_spec_installed.txt")){
        & $py -c "from pathlib import Path; import sys; from ${pkg}.run_central_admission import write_specs; write_specs(Path(sys.argv[1]), False)" $rt
        if($LASTEXITCODE){throw 'Flight calibration spec failed'}
        scp @scp "$rt/fixed.json" "vitis-vm:${hostDir}/"
        if($LASTEXITCODE){throw 'Flight calibration upload failed'}
        ssh @hop "scp -o BatchMode=yes $hostDir/fixed.json axu3egb:$remote/fixed.json"
        if($LASTEXITCODE){throw 'Flight calibration deployment failed'}
        $remote | Set-Content -LiteralPath "$rt/flight_spec_installed.txt" -Encoding ascii
    }
    if(!(Test-Path -LiteralPath "$rt/golden_verification.json")){
        $result=ssh @hop "ssh -o BatchMode=yes axu3egb '$binary --seven-model-goldens $remote/golden' 2> $hostDir/golden.stderr"
        if($LASTEXITCODE){throw 'Seven-model board golden test failed'}
        $result | Set-Content -LiteralPath "$rt/goldens_board.json" -Encoding utf8
        & $py -m "$pkg.seven_trials" goldens $out
        if($LASTEXITCODE){throw 'Golden mismatch'}
    }
    if(!(Test-Path -LiteralPath "$out/device/cost_audit.json")){
        $hostDir=(Get-Content -LiteralPath "$rt/build_host_path.txt" -Raw).Trim()
        & $py -m "$pkg.seven_trials" device-plan $out
        if($LASTEXITCODE){throw 'Replay input failed'}
        scp @scp "$out/device/raw237.bin" "$out/device/mixed.json" "vitis-vm:${hostDir}/"
        if($LASTEXITCODE){throw 'Replay upload failed'}
        ssh @hop "cd $hostDir && scp -o BatchMode=yes raw237.bin mixed.json axu3egb:$remote/ && ssh -o BatchMode=yes axu3egb 'cd $remote && chmod u+x capacity_replay && ./capacity_replay raw237.bin mixed.json --buffered' > mixed.jsonl 2> mixed.stderr"
        $code=$LASTEXITCODE
        scp @scp "vitis-vm:${hostDir}/mixed.jsonl" "vitis-vm:${hostDir}/mixed.stderr" "$out/device/"
        if($code -or $LASTEXITCODE){throw 'Replay did not complete'}
        & $py -m "$pkg.seven_trials" device-audit $out
        if($LASTEXITCODE){throw 'Replay audit failed'}
    }
    if($Base19 -and !(Test-Path -LiteralPath "$rt/arm_regressions.ok")){
        $tests='base19_calendar_arm base19_mixed_arm base19_yield_arm base19_activation_arm'
        ssh @hop "cd $hostDir && scp -p -o BatchMode=yes $tests axu3egb:$remote/ && ssh -o BatchMode=yes axu3egb 'cd $remote && sha256sum $tests && ./base19_calendar_arm && ./base19_mixed_arm && ./base19_yield_arm && ./base19_activation_arm'" |
            Set-Content -LiteralPath "$rt/arm_regressions.log"
        if($LASTEXITCODE){throw 'Base 19 ARM socket-free regression failed'}
        '0' | Set-Content -LiteralPath "$rt/arm_regressions.ok" -Encoding ascii
    }
    foreach($phase in $Stages){
        if($phase -eq 'setup'){continue}
        $folder="$out/$phase"
        if($Base19 -and $phase -like 'segment_*'){
            $folder="$out/segment_design/$($phase.Substring(8))"
        }
        if($Base19){
            if(!(Test-Path -LiteralPath "$folder/gate3_freeze.json")){
                if($phase -like 'segment_*'){throw "Segment phase must have a frozen plan: $phase"}
                $segmentArgs=@()
                if($phase -eq 'formal' -and (Test-Path "$out/segment_design/qualification.json")){
                    $segmentArgs=@('--segment-evidence',"$out/segment_design/qualification.json")
                }
                & $py -m "$pkg.base19_trials" $phase $out @segmentArgs
                if($LASTEXITCODE){throw "Cannot freeze $phase"}
                if($phase -in 'guarded','calibrate','equal' -and !(Test-Path -LiteralPath "$folder/gate3_freeze.json")){continue}
            }
        }else{
            & $py -m "$pkg.seven_trials" $phase $out
            if($LASTEXITCODE){throw "Cannot freeze $phase"}
        }
        if(!(Test-Path -LiteralPath "$folder/runtime/arm_resources")){
            Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$folder/runtime" -Recurse
            Copy-Item -LiteralPath "$rt/board_binary.txt","$rt/goldens_board.json" -Destination "$folder/runtime"
        }
        & (Join-Path $PSScriptRoot 'run_large_pool.ps1') -Output $folder -Stage six-gate-risk
        if($Base19 -and $phase -like 'segment_*'){
            & $py -m "$pkg.base19_segment" audit --out "$out/segment_design" --stage $phase.Substring(8)
        }else{
            & $py -c "import sys; from pathlib import Path; from ${pkg}.time_joint_audit import evaluate; evaluate(Path(sys.argv[1]), sys.argv[2])" $out $phase
        }
        if($LASTEXITCODE){throw "Cannot audit $phase"}
    }
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $record=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($record.token -eq $owner){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
