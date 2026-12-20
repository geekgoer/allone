param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$dest="$root/model/device_rotation"
if(!(Test-Path "$dest/provenance.json") -or (Test-Path "$dest/device.jsonl") -or (Test-Path "$dest/attempt.json")){throw 'No new frozen model-input batch'}
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock|Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='seven-model same-state board replay'}|ConvertTo-Json|Set-Content "$lock/owner.json"
    if(netstat -ano -p tcp|Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim busy'}
    $hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
    $scp=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "df -h /; ps"'
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tail_recovery|ps_obligation|capacity_replay|segment_probe'){throw 'Board unavailable or busy'}
    $binary=(Get-Content "$root/runtime/board_binary.txt" -Raw).Trim()
    if($binary -notmatch '^/home/root/route_b_sched_parallel48_[A-Za-z0-9]+/ps_central_admission$'){throw 'Wrong current deployment'}
    $remote="$($binary.Substring(0,$binary.LastIndexOf('/')))/model_replay_$($token.Substring(0,8))"
    $vm=(ssh @hop 'mktemp -d /tmp/route_b_parallel48_model_XXXXXX').Trim()
    if($LASTEXITCODE -or $vm -notmatch '^/tmp/route_b_parallel48_model_[A-Za-z0-9]+$'){throw 'Vitis directory failed'}
    @{remote=$remote;vm=$vm;token=$token;time=(Get-Date -Format o)}|ConvertTo-Json|Set-Content "$dest/attempt.json"
    scp @scp "$dest/vectors.bin" "$dest/schedule.json" "vitis-vm:$vm/"
    if($LASTEXITCODE){throw 'Input upload failed'}
    ssh @hop "ssh -o BatchMode=yes axu3egb 'mkdir $remote && cp /home/root/route_b_sched_model_segment_3DOqYv/replay/capacity_replay $remote/ && sha256sum $remote/capacity_replay' && cd $vm && scp -o BatchMode=yes vectors.bin schedule.json axu3egb:$remote/"
    if($LASTEXITCODE){throw 'Board input copy failed'}
    ssh @hop "cd $vm && ssh -o BatchMode=yes axu3egb 'cd $remote && ./capacity_replay vectors.bin schedule.json --buffered > device.jsonl' > device.stdout 2> device.stderr && scp -o BatchMode=yes axu3egb:$remote/device.jsonl ."
    $code=$LASTEXITCODE
    scp @scp "vitis-vm:$vm/device.stdout" "vitis-vm:$vm/device.stderr" "$dest/"
    if($code -or $LASTEXITCODE){throw 'Device replay failed, first attempt retained'}
    scp @scp "vitis-vm:$vm/device.jsonl" "$dest/"
    if($LASTEXITCODE){throw 'Device retrieval failed'}
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"; [IO.Directory]::Delete($lock)
    }
}
