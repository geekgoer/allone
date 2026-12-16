param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Output).Path
$stage="$root/segment_flights"
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$owner=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
if($owner.output.Replace('\','/') -ne $root.Replace('\','/') -or
   !(Get-Process -Id $owner.pid -ErrorAction SilentlyContinue)){throw 'Missing parent lease'}
if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim is active'}
$remoteHost=(Get-Content -LiteralPath "$root/segmentation/flight_build_host.txt" -Raw).Trim()
$previous=(Get-Content -LiteralPath "$root/runtime/board_binary.txt" -Raw).Trim()
if($remoteHost -notmatch '^/tmp/route_b_seven_[A-Za-z0-9]+$' -or
   $previous -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'){
    throw 'Unexpected current seven-model deployment'
}
$previous=$previous.Substring(0,$previous.LastIndexOf('/'))
$rt="$stage/runtime"
New-Item -ItemType Directory -Path "$rt/arm_resources" -Force | Out-Null
$hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=6','vitis-vm')
$scp=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
scp @scp "vitis-vm:${remoteHost}/build_final/ps_central_admission" "vitis-vm:${remoteHost}/build_final/SHA256SUMS.txt" "$rt/arm_resources/"
if($LASTEXITCODE){throw 'Segment ARM binary not available'}
$study='controller_architecture_study.airsim_command_timing.seven_segment.study'
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
& $python -m $study flight $root
if($LASTEXITCODE){throw 'Segmented flight did not qualify from the board parity test'}
$deploy=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_sched_seven_XXXXXX"').Trim()
if($LASTEXITCODE -or $deploy -notmatch '^/home/root/route_b_sched_seven_[A-Za-z0-9]+$'){throw 'Board directory failed'}
ssh @hop "cd $remoteHost/build_final && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$deploy/ && cd .. && sha256sum -c arm_test_SHA256SUMS.txt && scp -p -o BatchMode=yes test_mixed_arm test_yield_arm axu3egb:$deploy/ && ssh -o BatchMode=yes axu3egb 'cp -r $previous/golden $previous/fixed.json $deploy/'"
if($LASTEXITCODE){throw 'Segment flight deployment failed'}
ssh @hop "ssh -o BatchMode=yes axu3egb 'cd $deploy && ./test_mixed_arm && ./test_yield_arm'" |
    Set-Content -LiteralPath "$root/segmentation/flight_arm_tests.log"
if($LASTEXITCODE){throw 'Segment flight ARM regression failed'}
"$deploy/ps_central_admission" | Set-Content -LiteralPath "$rt/board_binary.txt" -Encoding ascii
& (Join-Path $PSScriptRoot 'run_large_pool.ps1') -Output $stage -Stage six-gate-risk
& $python -m $study flight-audit $root
if($LASTEXITCODE){throw 'Segmented flight audit failed'}
$audit=Get-Content -LiteralPath "$root/segmentation/segment_flight_audit.json" -Raw | ConvertFrom-Json
if($audit.qualified){
    # The current development batch already captured its whole-network binary.
    # Select the segment-capable binary for the next freeze, with its own record.
    Copy-Item -LiteralPath "$root/runtime/board_binary.txt" -Destination "$root/runtime/whole_board_binary.txt"
    Copy-Item -LiteralPath "$rt/board_binary.txt" -Destination "$root/runtime/board_binary.txt"
    foreach($file in 'ps_central_admission','SHA256SUMS.txt'){
        Copy-Item -LiteralPath "$rt/arm_resources/$file" -Destination "$root/runtime/arm_resources/$file"
    }
}
