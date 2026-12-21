param([Parameter(Mandatory=$true)][string]$Output,[string]$DeviceDirectory)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$deploy="$root/device_build"
$device=if($DeviceDirectory){(Resolve-Path -LiteralPath $DeviceDirectory).Path}else{"$root/replay/device"}
$pilot="$deploy/runtime"
$hostArgs=@('-T','-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5',
            '-o','ServerAliveInterval=10','vitis-vm')
if(!(Test-Path -LiteralPath "$pilot/board_binary.txt")){
    & "$PSScriptRoot/pilot_board.ps1" -Output $deploy -InstallOnly
    if(!$?){throw 'Device replay deployment failed'}
}
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='Constrained model switch device replay'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593|41595)\s+.*LISTENING'){throw 'AirSim busy'}
    $binary=(Get-Content "$pilot/board_binary.txt" -Raw).Trim()
    $path=$binary.Substring(0,$binary.LastIndexOf('/'))
    $vm=(Get-Content "$pilot/build_host.txt" -Raw).Trim()
    if($path -notmatch '^/home/root/route_b_sched_tier3_[A-Za-z0-9]+$' -or
        $vm -notmatch '^/tmp/route_b_tier3_ps_[A-Za-z0-9]+$'){throw 'Rejected unexpected private path'}
    $status=ssh @hostArgs 'ssh -o BatchMode=yes axu3egb "df -h /; ps; test -c /dev/dpu && ! fuser /dev/dpu"'
    $status | Set-Content "$device/preflight.log"
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tail_recovery|ps_obligation|capacity_replay'){
        throw 'Shared board unavailable'
    }
    if(Test-Path "$device/raw.jsonl"){throw 'Raw output already registered'}
    $boardHash=(Get-FileHash "$device/board_work.json").Hash.ToLowerInvariant()
    $work=(ssh @hostArgs "ssh -o BatchMode=yes axu3egb 'mktemp -d $path/replay_XXXXXX'").Trim()
    if($LASTEXITCODE -or $work -notmatch ('^'+[regex]::Escape($path)+'/replay_[A-Za-z0-9]+$')){throw 'Private replay directory failed'}
    $work | Set-Content "$device/board_work_path.txt"
    [IO.File]::WriteAllText("$device/work.sha256",("$boardHash  constrained_work.json"+[char]10),[Text.Encoding]::ASCII)
    scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "$device/board_work.json" "vitis-vm:$vm/constrained_work.json"
    if($LASTEXITCODE){throw 'Input transfer failed'}
    scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "$device/work.sha256" "vitis-vm:$vm/constrained_work.sha256"
    if($LASTEXITCODE){throw 'Input manifest transfer failed'}
    $check="set -e; cd $work; sha256sum -c constrained_work.sha256; $binary --constrained-device $path/warmups $work/constrained_work.json > constrained_raw.jsonl 2> constrained_stderr.log; sha256sum constrained_raw.jsonl constrained_stderr.log > constrained.sha256"
    ssh @hostArgs "cd $vm && scp -q -o BatchMode=yes constrained_work.json constrained_work.sha256 axu3egb:$work/ && ssh -o BatchMode=yes axu3egb '$check'"
    $done=$LASTEXITCODE -eq 0
    ssh @hostArgs "cd $vm && scp -q -o BatchMode=yes axu3egb:$work/constrained_raw.jsonl axu3egb:$work/constrained_stderr.log ."
    scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "vitis-vm:$vm/constrained_raw.jsonl" "$device/raw.jsonl"
    scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "vitis-vm:$vm/constrained_stderr.log" "$device/board_stderr.log"
    if(!$done){throw 'Board replay failed. Partial results have been retained.'}
    ssh @hostArgs "cd $vm && scp -q -o BatchMode=yes axu3egb:$work/constrained.sha256 . && sha256sum -c constrained.sha256"
    if($LASTEXITCODE){throw 'Raw replay SHA check failed'}
    & 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe' -B -m controller_architecture_study.tier3_review.constrained_device audit --out $root --folder $device
    if($LASTEXITCODE){throw 'Board replay audit failed'}
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
