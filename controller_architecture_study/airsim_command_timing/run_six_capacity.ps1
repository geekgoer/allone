param([Parameter(Mandatory=$true)][string]$Output,[switch]$BuildOnly,[switch]$Repeat24)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$dir="$out/device"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$net=@('-o','BatchMode=yes','-o','BindAddress=192.168.77.1','-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185')
if(-not (Test-Path -LiteralPath "$dir/capacity_replay")) {
    $src=(ssh @net vitis-vm 'mktemp -d /tmp/tcs_capacity_replay_XXXXXX').Trim()
    if($LASTEXITCODE -ne 0 -or $src -notmatch '^/tmp/tcs_capacity_replay_[A-Za-z0-9]+$'){throw 'Replay build allocation failed'}
    $src | Set-Content -LiteralPath "$dir/build_host.txt" -Encoding ascii
    & scp @net "$PSScriptRoot/capacity_replay.cpp" "$PSScriptRoot/build_capacity_replay.sh" "vitis-vm:$src/"
    if($LASTEXITCODE -ne 0){throw 'Replay source upload failed'}
    $prior=(Get-Content -Raw -LiteralPath "$out/runtime/build_command.txt").Trim()
    if($prior -notmatch 'build_ps_central_admission.sh (.+) build_resources && file ') {throw 'Could not read the validated SDK arguments'}
    $command="cd $src && bash build_capacity_replay.sh $($Matches[1]) replay_build"
    $command | Set-Content -LiteralPath "$dir/build_command.txt" -Encoding ascii
    ssh @net vitis-vm "$command && cp replay_build/capacity_replay replay_build/SHA256SUMS.txt ."
    if($LASTEXITCODE -ne 0){throw 'Replay cross compilation failed'}
    scp @net "vitis-vm:$src/capacity_replay" "vitis-vm:$src/SHA256SUMS.txt" "$dir/"
    if($LASTEXITCODE -ne 0){throw 'Replay binary download failed'}
}
if($BuildOnly){exit 0}
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
if($Repeat24) {
    if(-not (Test-Path -LiteralPath "$dir/replay_freeze.json")) {throw 'Missing 24-stream repeat freeze'}
    & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output $dir -VitisBridge
    exit $LASTEXITCODE
}
& $python -m controller_architecture_study.airsim_command_timing.six_model_device freeze $dir
if($LASTEXITCODE -ne 0){throw 'Replay input freeze failed'}
& (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output $dir -VitisBridge
& $python -m controller_architecture_study.airsim_command_timing.six_model_device audit $dir
exit $LASTEXITCODE
