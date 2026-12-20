param([Parameter(Mandatory=$true)][string]$Output,[switch]$InstallOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$r="$root/runtime"; $d="$root/offline"
if(Test-Path "$r/board_binary.txt"){throw 'Board deployment already exists'}
$vm=(Get-Content "$r/build_host.txt" -Raw).Trim()
if($vm -notmatch '^/tmp/route_b_tier3_ps_[A-Za-z0-9]+$'){throw 'Invalid private build path'}
$hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=15','vitis-vm')
$scp=@('-q','-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
$lock=Join-Path (Resolve-Path -LiteralPath 'controller_architecture_study/results').Path 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
$attempt=if($InstallOnly){"$r/install_$($token.Substring(0,8))"}else{"$d/device_attempt_$($token.Substring(0,8))"}
New-Item -ItemType Directory -Path $attempt | Out-Null
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='13-model historical replay and private pilot installation'} |
        ConvertTo-Json | Set-Content "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim busy'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "df -h /; ps; test -c /dev/dpu; ! fuser /dev/dpu"'
    $status | Set-Content "$attempt/preflight.log"
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tier3_batch|tail_recovery|ps_obligation|capacity_replay'){throw 'Board unavailable or busy'}
    $remote=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_tier3_XXXXXX"').Trim()
    if($LASTEXITCODE -or $remote -notmatch '^/home/root/route_b_sched_tier3_[A-Za-z0-9]+$'){throw 'Cannot create private board directory'}
    "$remote" | Set-Content "$attempt/board_path.txt"
    $old='/home/root/route_b_tier3check_t7NDGlc0/tier3_batch'
    $oldHash='d31ab4203c87ba571fe6bfa8a85567dd8193db3fd680fc5f0aa6946bfdd20788'
    $psHash=(Get-FileHash -LiteralPath "$r/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
    $extra=''
    if(!$InstallOnly){
        scp @scp "$d/inputs.txt" "$d/measure.schedule" "vitis-vm:$vm/"
        if($LASTEXITCODE){throw 'Historical input transfer failed'}
        $extra='inputs.txt measure.schedule'
    }
    ssh @hop "cd $vm && scp -q -r -o BatchMode=yes build/ps_central_admission golden warmups $extra axu3egb:$remote/"
    if($LASTEXITCODE){throw 'Board copy failed'}
    $boardCode="set -e; cd $remote; cp $old ./tier3_batch; cp /home/root/route_b_sched_model_segment_3DOqYv/fixed.json .; sha256sum ps_central_admission tier3_batch fixed.json"
    $hashes=ssh @hop "ssh -o BatchMode=yes axu3egb '$boardCode'"
    $hashes | Set-Content "$attempt/executables.sha256"
    if($LASTEXITCODE -or $hashes -notcontains "$psHash  ps_central_admission" -or $hashes -notcontains "$oldHash  tier3_batch"){throw 'Private binary identity differs'}
    $gold=ssh @hop "ssh -o BatchMode=yes axu3egb 'cd $remote && ./ps_central_admission --seven-model-goldens golden'"
    if($LASTEXITCODE){throw 'Private golden failed'}
    $gold | Set-Content "$r/goldens_board.json"
    $py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
    & $py -B -m controller_architecture_study.tier3_review.pilot_runtime $root --goldens
    if($LASTEXITCODE){throw 'Private golden verification failed'}
    "$remote/ps_central_admission" | Set-Content "$r/board_binary.txt"
    if($InstallOnly){return}
    ssh @hop "cd $vm && ssh -o BatchMode=yes axu3egb 'cd $remote && ./tier3_batch inputs.txt measure.schedule - measurements >measurements.log 2>&1 && sha256sum measurements.csv measurements.log >data.sha256' && scp -q -o BatchMode=yes axu3egb:$remote/measurements.csv axu3egb:$remote/measurements.log axu3egb:$remote/data.sha256 . && sha256sum -c data.sha256"
    if($LASTEXITCODE){throw 'Historical replay failed. Private board attempt retained.'}
    scp @scp "vitis-vm:$vm/measurements.csv" "vitis-vm:$vm/measurements.log" "vitis-vm:$vm/data.sha256" "$attempt/"
    if($LASTEXITCODE){throw 'Historical result retrieval failed'}
    $ok=$true
    foreach($i in Get-Content "$attempt/data.sha256") {
        $hash,$file=$i -split '\s+',2
        if($file -notin @('measurements.csv','measurements.log') -or (Get-FileHash "$attempt/$file").Hash -ne $hash){$ok=$false}
    }
    if(!$ok){throw 'Historical file identity differs'}
    Rename-Item -LiteralPath $attempt -NewName device
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"; [IO.Directory]::Delete($lock)
    }
}
