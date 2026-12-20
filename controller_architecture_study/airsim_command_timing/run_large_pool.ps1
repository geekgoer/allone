param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][ValidateSet('develop','device','formal','equal-cost','six-develop','six-technical','six-closed','six-mirror','six-link','six-rate16','six-elastic','six-gust45','six-gate-risk')][string]$Stage,
      [switch]$VitisBridge,
      [switch]$RetryEqualCost12,
      [switch]$Gust45Continue,
      [ValidateRange(15,360)][int]$StartupSeconds=50,
      [ValidateRange(0,24)][int]$MaxNewTrials=0,
      [ValidateRange(0,20)][double]$MemoryFloorGiB=0,
      [ValidateRange(0,20)][double]$CommitFloorGiB=0,
      [string]$TraceProject='')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$runtime="$out/runtime"
if($Stage -eq 'six-gate-risk' -and (Test-Path -LiteralPath "$runtime/pause_before_next_launch.txt")){
    throw (Get-Content -Raw -LiteralPath "$runtime/pause_before_next_launch.txt")
}
if($Stage -eq 'equal-cost') {
    $frozen=(Resolve-Path -LiteralPath 'controller_architecture_study/results/central_large_pool_20261210_001').Path
    $runtime="$frozen/runtime"
    foreach($p in @('runtime','profile')) { New-Item -ItemType Directory -Force -Path "$out/$p" | Out-Null }
    if(-not (Test-Path -LiteralPath "$out/profile/profile.json")) {
        Copy-Item -LiteralPath "$frozen/profile/profile.json" -Destination "$out/profile/profile.json"
    }
}
$board=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=5','vitis-vm')
$flyOptions=@()
if($MaxNewTrials){$flyOptions+=@('--max-new-trials',$MaxNewTrials)}
if($MemoryFloorGiB){$flyOptions+=@('--memory-floor-gib',$MemoryFloorGiB.ToString([Globalization.CultureInfo]::InvariantCulture))}
if($CommitFloorGiB){$flyOptions+=@('--commit-floor-gib',$CommitFloorGiB.ToString([Globalization.CultureInfo]::InvariantCulture))}
if($Gust45Continue) {
    if($Stage -ne 'six-gust45'){throw 'Gust45Continue requires six-gust45'}
    $flyOptions+=@('--gust45-continue')
}
if($RetryEqualCost12) {
    if($Stage -ne 'equal-cost'){throw 'RetryEqualCost12 requires the equal-cost stage'}
    $flyOptions+=@('--retry-equal-cost-12')
}
if($VitisBridge) {
    if($Stage -ne 'equal-cost' -and $Stage -notlike 'six-*'){throw 'VitisBridge is unavailable for this stage'}
    $board=@('-o','BatchMode=yes','-b','192.168.77.1','-o','ConnectTimeout=5',
             '-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185','vitis-vm')
    $flyOptions+=@('--vitis-bridge')
}
$status=ssh @board 'ssh -o BatchMode=yes axu3egb "ps; netstat -anu"'
if($LASTEXITCODE -or $status -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments|capacity_replay') { throw 'Board unavailable or busy' }
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
if($Stage -eq 'six-closed') {
    & $python -m controller_architecture_study.airsim_command_timing.six_model_flight closed-gate $out
    if($LASTEXITCODE -or -not (Test-Path -LiteralPath "$out/sim_six_closed.json")) { throw 'Six-model closure gate not met' }
}
if($Stage -eq 'device') {
    $device="$out/device"
    if(-not (Test-Path -LiteralPath "$device/replay_freeze.json")) {
        & $python -m controller_architecture_study.airsim_command_timing.large_pool_device freeze $device
        if($LASTEXITCODE){throw 'Cannot freeze replay'}
    }
    $vitis=(ssh @board 'mktemp -d /tmp/tcs_capacity_replay_XXXXXX').Trim()
    if($LASTEXITCODE -or $vitis -notmatch '^/tmp/tcs_capacity_replay_[A-Za-z0-9]+$'){throw 'Cannot allocate replay build directory'}
    $vitis | Set-Content -LiteralPath "$device/build_host.txt" -Encoding ascii
    $prior='controller_architecture_study/results/central_dpu_capacity_20261209_002/capacity_replay'
    Copy-Item -LiteralPath $prior -Destination "$device/capacity_replay"
    $hash=(Get-FileHash -LiteralPath $prior).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText("$device/SHA256SUMS.txt", "$hash  capacity_replay`n", [Text.Encoding]::ASCII)
    scp -o BatchMode=yes -o BindAddress=192.168.125.1 "$device/capacity_replay" "$device/SHA256SUMS.txt" "vitis-vm:$vitis/"
    if($LASTEXITCODE){throw 'Cannot upload board replay binary'}
    ssh @board "chmod +x $vitis/capacity_replay"
    if($LASTEXITCODE){throw 'Cannot mark board replay binary executable'}
    & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output $device -BindAddress 192.168.125.1
    & $python -m controller_architecture_study.airsim_command_timing.large_pool_device audit $device
    exit $LASTEXITCODE
}
$port=41593
if(netstat -ano -p tcp | Select-String ":$port\s+.*LISTENING") { throw 'Private AirSim port busy' }
$record="$runtime/board_binary.txt"
if(-not (Test-Path -LiteralPath $record)) {
    if($Stage -eq 'equal-cost'){throw 'The frozen large-pool deployment record is missing'}
    $hostWork=(Get-Content -LiteralPath "$runtime/build_host_path.txt" -Raw).Trim()
    if($hostWork -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$') { throw 'Unrecognized Vitis build directory' }
    $install=(ssh @board 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/tcs_large_pool_XXXXXX"').Trim()
    if($LASTEXITCODE -or $install -notmatch '^/home/root/tcs_large_pool_[A-Za-z0-9]+$') { throw 'Cannot prepare isolated deployment' }
    ssh @board "cd $hostWork/build_resources && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$install/"
    if($LASTEXITCODE){throw 'Board deployment failed'}
    "$install/ps_central_admission" | Set-Content -Encoding ascii -LiteralPath $record
}
$binary=(Get-Content -Raw -LiteralPath $record).Trim()
$requiredBinary=if($Stage -eq 'six-gate-risk'){'^/home/root/route_b_sched_[A-Za-z0-9_]+/ps_central_admission$'}else{'^/home/root/tcs_large_pool_[A-Za-z0-9]+/ps_central_admission$'}
if($binary -notmatch $requiredBinary) {throw 'Unexpected board executable'}
$expected=(Get-FileHash -LiteralPath "$runtime/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
$seen=ssh @board "ssh -o BatchMode=yes axu3egb 'sha256sum $binary'"
if($LASTEXITCODE -or $seen -notlike "$expected *") {throw 'Board executable hash mismatch'}
$seen | Add-Content -LiteralPath "$out/runtime/board_verify.log"
if($binary -match '^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'){
    $sevenRoot=Split-Path -Parent $out
    $queued="$sevenRoot/segmentation/probe_before_flight.txt"
    if((Test-Path -LiteralPath $queued) -and !(Test-Path -LiteralPath "$sevenRoot/segmentation/probe_summary.json")){
        $probeBuild=(Get-Content -LiteralPath $queued -Raw).Trim()
        try{
            & (Join-Path $PSScriptRoot 'run_seven_segment_probe.ps1') -Output $sevenRoot -VitisDirectory $probeBuild
        } catch {
            $_ | Out-String | Set-Content -LiteralPath "$sevenRoot/segmentation/probe_launcher_error.txt"
            Write-Warning 'Segment probe did not complete. Proceeding with whole-network flights.'
        }
    }
    if((Split-Path -Leaf $out) -eq 'development' -and
       (Test-Path -LiteralPath "$sevenRoot/segmentation/probe_summary.json") -and
       (Test-Path -LiteralPath "$sevenRoot/segmentation/flight_build_host.txt") -and
       !(Test-Path -LiteralPath "$sevenRoot/segmentation/segment_flight_audit.json")){
        try{
            & (Join-Path $PSScriptRoot 'run_seven_segment_flights.ps1') -Output $sevenRoot
        } catch {
            $_ | Out-String | Set-Content -LiteralPath "$sevenRoot/segmentation/flight_launcher_error.txt"
            Write-Warning 'Segment flight gate did not pass. Continuing whole-network comparison.'
        }
    }
    $pairPlan="$sevenRoot/segmentation/pair_before_formal.txt"
    if((Split-Path -Leaf $out) -eq 'formal' -and (Test-Path -LiteralPath $pairPlan) -and
       !(Test-Path -LiteralPath "$sevenRoot/segmentation/device_pairs.csv")){
        try{
            $pairBuild=(Get-Content -LiteralPath $pairPlan -Raw).Trim()
            & (Join-Path $PSScriptRoot 'run_seven_segment_probe.ps1') -Output $sevenRoot -VitisDirectory $pairBuild -PairReplay
        } catch {
            $_ | Out-String | Set-Content -LiteralPath "$sevenRoot/segmentation/pair_launcher_error.txt"
            Write-Warning 'Pair replay did not complete. Continuing the flight contrast.'
        }
    }
}
if($Stage -like 'six-*' -and -not (Test-Path -LiteralPath "$out/runtime/goldens_board.json")) {
    if($binary -match '^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'){
        $goldenRoot=$binary.Substring(0,$binary.LastIndexOf('/'))
        $lines=ssh @board "ssh -o BatchMode=yes axu3egb '$binary --seven-model-goldens $goldenRoot/golden'"
    } else {
        $lines=ssh @board "ssh -o BatchMode=yes axu3egb '$binary --six-model-goldens /home/root/board_package_requant18_release001/golden'"
    }
    if($LASTEXITCODE){throw 'Board golden test failed'}
    $lines | Set-Content -LiteralPath "$out/runtime/goldens_board.json" -Encoding utf8
}
$project=(Resolve-Path -LiteralPath 'controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed').Path
$referenceFile='controller_architecture_study/results/central_bend_severity_20261210_001/plugin_hash.txt'
if($TraceProject) {
    $project=(Resolve-Path -LiteralPath $TraceProject).Path
    if($Stage -ne 'six-gate-risk' -or $project -notmatch 'central_48_parallel_[A-Za-z0-9_]+[\\/]segment[\\/]Blocks_trace$'){
        throw 'Only the private physical trace project is allowed'
    }
    $referenceFile=Join-Path (Split-Path -Parent $project) 'trace_dll_sha256.txt'
}
$plugin=(Get-FileHash -LiteralPath "$project/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll").Hash
$old=(Get-Content -Raw -LiteralPath $referenceFile).Trim()
if($plugin -ne $old){throw 'Different contact plugin'}
$plugin | Set-Content -LiteralPath "$out/runtime/plugin_hash.txt"
$key=(Get-Date -Format 'yyyyMMdd_HHmmss')
$log="$out/engine_${Stage}_${key}.log"
$simSettings=if($Stage -eq 'six-closed'){"$out/sim_six_closed.json"}elseif($Stage -eq 'six-link'){"$out/sim_fleet24.json"}elseif($Stage -in 'six-rate16','six-elastic','six-gust45','six-gate-risk'){"$out/sim_model16.json"}else{"$project/diagnostic_settings.json"}
if($Stage -in 'six-gust45','six-gate-risk' -and (netstat -ano -p tcp | Select-String ':41451\s+.*LISTENING')) { throw 'Shared AirSim port busy' }
$flag=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{2}" -abslog="{1}"' -f $project,$log,$simSettings)
$sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flag
"$Stage $($sim.Id)" | Add-Content -LiteralPath "$out/runtime/blocks.log"
try {
    $ready=$null
    $until=(Get-Date).AddSeconds($StartupSeconds)
    while((Get-Date) -lt $until) {
        $ready=netstat -ano -p tcp | Select-String (":$port\s+.*LISTENING\s+{0}\s*$" -f $sim.Id)
        if($ready){break}
        if($sim.HasExited){throw 'AirSim exited'}
        Start-Sleep -Milliseconds 500
    }
    if(-not $ready){throw 'AirSim readiness timeout'}
    $env:OPENBLAS_NUM_THREADS='1'
    & $python -u -m controller_architecture_study.airsim_command_timing.large_pool_flight $Stage $out --binary $binary --log $log --port $port @flyOptions
    if($LASTEXITCODE){throw 'Flight stage interrupted. See the individual attempt records.'}
} finally {
    if(-not $sim.HasExited){Stop-Process -InputObject $sim}
}
