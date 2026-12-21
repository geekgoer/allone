param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$rt="$root/runtime"
$prior='controller_architecture_study/results/central_48_parallel_20261219_001/runtime'
if(Test-Path "$rt/board_binary.txt"){throw 'Deployment already registered'}
New-Item -ItemType Directory -Force "$rt/arm_resources"|Out-Null
Copy-Item -LiteralPath "$prior/seven_profile.json","$prior/source.tar","$prior/build.sh" -Destination $rt
$hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=15','vitis-vm')
$copy=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
$vm=(ssh @hop 'mktemp -d /tmp/route_b_contact48_XXXXXX').Trim()
if($LASTEXITCODE -or $vm -notmatch '^/tmp/route_b_contact48_[A-Za-z0-9]+$'){throw 'Cannot reserve a build directory'}
$vm|Set-Content "$rt/build_host.txt"
scp @copy "$rt/source.tar" "$rt/build.sh" "vitis-vm:$vm/"
if($LASTEXITCODE){throw 'Build source upload failed'}
ssh @hop "cd $vm && bash build.sh" | Tee-Object -FilePath "$rt/build.log"
if($LASTEXITCODE){throw 'ARM build failed'}
scp @copy "vitis-vm:$vm/build_final/ps_central_admission" "$rt/arm_resources/"
if($LASTEXITCODE){throw 'ARM copy failed'}
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock|Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='48 aircraft contact study deployment'}|
        ConvertTo-Json|Set-Content "$lock/owner.json"
    if(netstat -ano -p tcp|Select-String ':(41451|41593|41595)\s+.*LISTENING'){throw 'AirSim ports in use'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "df -h /; ps; test -c /dev/dpu && ! fuser /dev/dpu"'
    $status|Set-Content "$rt/board_before.log"
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tail_recovery|ps_obligation|capacity_replay'){
        throw 'Board unavailable or in use'
    }
    $remote=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_contact48_XXXXXX"').Trim()
    if($LASTEXITCODE -or $remote -notmatch '^/home/root/route_b_sched_contact48_[A-Za-z0-9]+$'){throw 'Cannot reserve deployment'}
    ssh @hop "cd $vm/build_final && scp -p -o BatchMode=yes ps_central_admission feedback_arm next2_arm continuity_arm axu3egb:$remote/"
    if($LASTEXITCODE){throw 'Board deployment failed'}
    $check="set -e; cd $remote; cp /home/root/route_b_sched_model_segment_3DOqYv/fixed.json .; sha256sum ps_central_admission fixed.json; ./feedback_arm; ./next2_arm; ./continuity_arm"
    $result=ssh @hop "ssh -o BatchMode=yes axu3egb '$check'"
    $result|Set-Content "$rt/deploy.log"
    $hash=(Get-FileHash "$rt/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
    if($LASTEXITCODE -or "$hash  ps_central_admission" -notin $result){throw 'Board ARM check failed'}
    $gold=ssh @hop "ssh -o BatchMode=yes axu3egb '$remote/ps_central_admission --seven-model-goldens /home/root/route_b_sched_seven_RHu4Re/golden'"
    if($LASTEXITCODE){throw 'Board golden check failed'}
    $gold | Set-Content "$rt/goldens_board.json" -Encoding utf8
    "$remote/ps_central_admission" | Set-Content "$rt/board_binary.txt"
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
