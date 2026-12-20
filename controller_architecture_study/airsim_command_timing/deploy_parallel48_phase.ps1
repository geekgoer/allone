param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$stage="$root/segment/build_phase_verified"
if(Test-Path "$stage/board_binary.txt"){throw 'The private deployment is already registered'}
$remote=(Get-Content -Raw -LiteralPath "$stage/build_host.txt").Trim()
if($remote -notmatch '^/tmp/route_b_parallel48_phase_[A-Za-z0-9]+$'){throw 'Invalid build path'}
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
$hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
New-Item -ItemType Directory -Path $lock|Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='segment phase deployment'}|ConvertTo-Json|Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp|Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim busy'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "df -h /; ps"'
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tail_recovery|ps_obligation|capacity_replay|segment_probe'){throw 'Board unavailable or busy'}
    $status | Set-Content -LiteralPath "$stage/board_before.log"
    $dir=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_parallel48_phase_XXXXXX"').Trim()
    if($LASTEXITCODE -or $dir -notmatch '^/home/root/route_b_sched_parallel48_phase_[A-Za-z0-9]+$'){throw 'Cannot make private deploy area'}
    New-Item -ItemType Directory -Path "$stage/arm_resources" | Out-Null
    scp -o BatchMode=yes -o BindAddress=192.168.125.1 "vitis-vm:$remote/build_final/ps_central_admission" "$stage/arm_resources/"
    if($LASTEXITCODE){throw 'Cannot fetch verified ARM artifact'}
    $expected=(Get-FileHash -LiteralPath "$stage/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
    ssh @hop "cd $remote/build_final && sha256sum -c SHA256SUMS.txt && scp -o BatchMode=yes ps_central_admission phase_arm axu3egb:$dir/"
    if($LASTEXITCODE){throw 'Cannot deploy phase version'}
    $witness=ssh @hop "ssh -o BatchMode=yes axu3egb 'cd $dir && cp /home/root/route_b_sched_model_segment_3DOqYv/fixed.json . && sha256sum ps_central_admission fixed.json && ./phase_arm'"
    if($LASTEXITCODE -or ($witness -join ' ') -notlike "*$expected*"){throw 'Phase deploy test or hash failed'}
    $witness | Set-Content -LiteralPath "$stage/deployment.log"
    $g=ssh @hop "ssh -o BatchMode=yes axu3egb '$dir/ps_central_admission --seven-model-goldens /home/root/route_b_sched_seven_RHu4Re/golden'"
    if($LASTEXITCODE){throw 'Phase goldens failed'}
    $g | Set-Content -LiteralPath "$stage/goldens_board.json"
    "$dir/ps_central_admission" | Set-Content -LiteralPath "$stage/board_binary.txt"
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"; [IO.Directory]::Delete($lock)
    }
}
