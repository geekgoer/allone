param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$r="$root/v2/runtime"; $d="$root/flight_inputs"
if(!(Test-Path "$d/measure.schedule") -or (Test-Path "$d/device")){throw 'No new frozen flight input batch'}
$vm=(Get-Content "$r/build_host.txt" -Raw).Trim()
$bin=(Get-Content "$r/board_binary.txt" -Raw).Trim()
if($vm -notmatch '^/tmp/route_b_tier3_ps_[A-Za-z0-9]+$' -or $bin -notmatch '^/home/root/route_b_sched_tier3_[A-Za-z0-9]+/ps_central_admission$'){throw 'Invalid private paths'}
$hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=15','vitis-vm')
$scp=@('-q','-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
$lock=Join-Path (Resolve-Path -LiteralPath 'controller_architecture_study/results').Path 'route_b_shared_board.lock'
$id=[guid]::NewGuid().ToString()
$name="followup_$($id.Substring(0,8))"; $parent=$bin.Substring(0,$bin.LastIndexOf('/')); $remote="$parent/$name"
$attempt="$d/attempt_$($id.Substring(0,8))"
New-Item -ItemType Directory -Path $attempt | Out-Null
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$id;pid=$PID;output=$root;purpose='independent flight-input replay'} | ConvertTo-Json | Set-Content "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim busy'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "df -h /; ps; test -c /dev/dpu; ! fuser /dev/dpu"'
    $status | Set-Content "$attempt/preflight.log"
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tier3_batch|tail_recovery|ps_obligation|capacity_replay'){throw 'Board unavailable or busy'}
    $hash=ssh @hop "ssh -o BatchMode=yes axu3egb 'sha256sum $parent/tier3_batch && mkdir $remote'"
    if($LASTEXITCODE -or $hash -notlike 'd31ab4203c87ba571fe6bfa8a85567dd8193db3fd680fc5f0aa6946bfdd20788 *'){throw 'Replay binary identity mismatch'}
    $remote | Set-Content "$attempt/board_path.txt"
    ssh @hop "mkdir $vm/$name"
    if($LASTEXITCODE){throw 'Vitis replay directory unavailable'}
    scp @scp "$d/inputs.txt" "$d/measure.schedule" "vitis-vm:$vm/$name/"
    if($LASTEXITCODE){throw 'Flight input upload failed'}
    ssh @hop "cd $vm/$name && scp -q -o BatchMode=yes inputs.txt measure.schedule axu3egb:$remote/ && ssh -o BatchMode=yes axu3egb 'cd $remote && ../tier3_batch inputs.txt measure.schedule - measurements >measurements.log 2>&1 && sha256sum measurements.csv measurements.log > data.sha256' && scp -q -o BatchMode=yes axu3egb:$remote/measurements.csv axu3egb:$remote/measurements.log axu3egb:$remote/data.sha256 . && sha256sum -c data.sha256"
    if($LASTEXITCODE){throw 'Flight input replay failed'}
    scp @scp "vitis-vm:$vm/$name/measurements.csv" "vitis-vm:$vm/$name/measurements.log" "vitis-vm:$vm/$name/data.sha256" "$attempt/"
    if($LASTEXITCODE){throw 'Replay retrieval failed'}
    foreach($line in Get-Content "$attempt/data.sha256") {
        $h,$file=$line -split '\s+',2
        if($file -notin @('measurements.csv','measurements.log') -or (Get-FileHash "$attempt/$file").Hash -ne $h){throw 'Replay file identity mismatch'}
    }
    Rename-Item -LiteralPath $attempt -NewName device
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $id){
        Remove-Item -LiteralPath "$lock/owner.json"; [IO.Directory]::Delete($lock)
    }
}
