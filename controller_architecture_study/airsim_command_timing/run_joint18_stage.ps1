param(
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Python = 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe',
    [string]$ExistingBlocks = 'controller_architecture_study/results/central_turn_models_20261207_001/Blocks_audit',
    [switch]$Solo,
    [ValidateSet('switchback','duel','transfer','recheck','pipeline','segments','window','jointpilot','jointcompare','jointreference','gatesidewind','routegust','dispatchduel','segmentlive','collision','gateguard','gateguardextra','gateduration')][string]$NextTrial,
    [switch]$Formal
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$Output = (Resolve-Path -LiteralPath $Output).Path
$mod = 'controller_architecture_study.airsim_command_timing.run_joint18_stage'
$build = 'build_v2'
$localBuild = 'arm_build'
$pointer = 'board_binary.txt'
$action = 'run'
if ($Solo) {
    $mod = 'controller_architecture_study.airsim_command_timing.joint18_single_stage'
    $build = 'build_solo'
    $localBuild = 'arm_build_solo'
    $pointer = 'board_solo_binary.txt'
}
if ($NextTrial) {
    if ($Solo) { throw 'Select one experiment.' }
    $mod = if ($NextTrial -eq 'switchback') {
        'controller_architecture_study.airsim_command_timing.run_switchback'
    } elseif ($NextTrial -eq 'duel') { 'controller_architecture_study.airsim_command_timing.run_joint_duel' }
    elseif ($NextTrial -eq 'transfer') { 'controller_architecture_study.airsim_command_timing.run_switch_transfer' }
    else { 'controller_architecture_study.airsim_command_timing.run_resource_study' }
    $build = "build_$NextTrial"
    $localBuild = "arm_$NextTrial"
    $pointer = "board_${NextTrial}_binary.txt"
}
if ($Formal) {
    if ($NextTrial -ne 'transfer') { throw 'Formal uses the validated transfer runtime.' }
    $action = 'formal'
}
if ($NextTrial -in @('recheck','pipeline','segments','window','jointpilot','jointcompare','jointreference','gatesidewind','routegust','dispatchduel','collision','gateguard','gateguardextra','gateduration')) {
    $action=$NextTrial
    $build='build_resources'
    $localBuild='arm_resources'
    $pointer='board_resources_binary.txt'
}
if ($NextTrial -in @('jointpilot','jointcompare','jointreference')) {
    $mod='controller_architecture_study.airsim_command_timing.run_joint_policy'
}
if ($NextTrial -eq 'gatesidewind') {
    $mod='controller_architecture_study.airsim_command_timing.gate_wind_study'
}
if ($NextTrial -eq 'routegust') {
    $mod='controller_architecture_study.airsim_command_timing.route_gust'
}
if ($NextTrial -eq 'dispatchduel') {
    $mod='controller_architecture_study.airsim_command_timing.dispatch_duel'
}
if ($NextTrial -eq 'collision') {
    $mod='controller_architecture_study.airsim_command_timing.collision_study'
}
if ($NextTrial -in @('gateguard','gateguardextra')) {
    $mod='controller_architecture_study.airsim_command_timing.gate_guard_study'
}
if ($NextTrial -eq 'gateduration') {
    $mod='controller_architecture_study.airsim_command_timing.gate_duration_study'
}
if ($NextTrial -eq 'segmentlive') {
    $mod='controller_architecture_study.airsim_command_timing.run_segment_live'
    $build='build_duel'
    $localBuild='arm_duel'
    $pointer='board_duel_binary.txt'
}
$snapshot = ssh -o BatchMode=yes vitis-vm 'ssh -o BatchMode=yes axu3egb "ps; netstat -anu"'
if ($LASTEXITCODE -ne 0 -or $snapshot -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments') {
    throw 'Board is unavailable or running another experiment.'
}
if (netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING') { throw 'AirSim 41593 is occupied.' }
$w = (Get-Content -LiteralPath "$Output/build_host_path.txt" -Raw).Trim()
if ($w -notmatch '^/tmp/tcs_joint18_(?:main|switchback|resources)_[A-Za-z0-9]+$') { throw 'Invalid build directory.' }
$checksum = (Get-Content -LiteralPath "$Output/$localBuild/SHA256SUMS.txt").Split(' ')[0]
$hash = (Get-FileHash -LiteralPath "$Output/$localBuild/ps_central_admission").Hash.ToLowerInvariant()
if ($hash -cne $checksum) { throw 'ARM binary hash mismatch.' }
if (Test-Path -LiteralPath "$Output/$pointer") {
    $binary = (Get-Content -LiteralPath "$Output/$pointer" -Raw).Trim()
} else {
    $install = ssh -o BatchMode=yes vitis-vm 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/tcs_joint18_live_XXXXXX"'
    if ($LASTEXITCODE -ne 0 -or $install -notmatch '^/home/root/tcs_joint18_live_[A-Za-z0-9]+$') { throw 'Could not allocate board directory.' }
    ssh -o BatchMode=yes vitis-vm "cd $w/$build && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission SHA256SUMS.txt axu3egb:${install}/"
    if ($LASTEXITCODE -ne 0) { throw 'Failed to copy ARM binary.' }
    $binary = "$install/ps_central_admission"
    $binary | Set-Content -Encoding ascii -LiteralPath "$Output/$pointer"
}
if ($binary -notmatch '^/home/root/tcs_joint18_live_[A-Za-z0-9]+/ps_central_admission$') { throw 'Invalid board binary path.' }
$remoteHash = ssh -o BatchMode=yes vitis-vm "ssh -o BatchMode=yes axu3egb 'sha256sum $binary; test -f /home/root/tcs_dnn_actions_20261201_001/validated/fixed.json'"
if ($LASTEXITCODE -ne 0 -or $remoteHash -notlike "$checksum *") { throw 'Board binary identity mismatch or missing baseline settings.' }
$remoteHash | Add-Content -LiteralPath "$Output/board_binary_verify.log"
$project = Join-Path $Output 'Blocks_joint18'
if (-not (Test-Path -LiteralPath "$project/Blocks.uproject")) {
    robocopy $ExistingBlocks $project /E /XD Saved Intermediate DerivedDataCache /NJH /NJS /NFL /NDL /NP
    if ($LASTEXITCODE -ge 8) { throw 'Isolated Blocks copy failed.' }
}
Get-FileHash -LiteralPath "$project/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll" |
    Format-List | Out-File -LiteralPath "$Output/blocks_dll.sha256.txt"
$flags = ('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ResX=640 -ResY=400 -settings="{0}/diagnostic_settings.json"' -f $project)
if ($NextTrial -in @('collision','gateguard','gateguardextra','gateduration')) { $flags += ' -ForceLogFlush' }
$editor = 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe'
$sim = Start-Process -PassThru -WindowStyle Hidden -FilePath $editor -ArgumentList $flags
$sim.Id | Add-Content -LiteralPath "$Output/blocks_processes.log"
try {
    $listener = $null
    for ($i = 0; $i -lt 50; $i++) {
        $listener = netstat -ano -p tcp | Select-String (':41593\s+.*LISTENING\s+{0}\s*$' -f $sim.Id)
        if ($listener) { break }
        if ($sim.HasExited) { throw 'Isolated Blocks exited before listening.' }
        Start-Sleep -Milliseconds 700
    }
    if (-not $listener) { throw 'Isolated Blocks readiness timed out.' }
    & $Python -u -m $mod $action $Output --binary $binary 2>> "$Output/flight_stderr.log" |
        Tee-Object -Append -FilePath "$Output/flight_terminal.log"
    if ($LASTEXITCODE -ne 0) { throw 'Flight runner ended with an error.' }
} finally {
    if (-not $sim.HasExited) { Stop-Process -InputObject $sim -ErrorAction SilentlyContinue }
}
