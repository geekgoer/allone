param([Parameter(Mandatory=$true)][string]$Output,
      [string]$Python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe',
      [string]$ComparisonOutput,
      [switch]$ContactStudy,
      [switch]$BendSeverity,
      [switch]$RetryTechnical)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$study=$out
if($ComparisonOutput) { $study=(Resolve-Path -LiteralPath $ComparisonOutput).Path }
$sshArgs=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
$status=ssh @sshArgs 'ssh -o BatchMode=yes axu3egb "ps; netstat -anu"'
if($LASTEXITCODE -or $status -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments') { throw 'Board unavailable or busy' }
if(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING') { throw 'AirSim port 41593 busy' }
$hostWork=(Get-Content "$out/build_host_path.txt" -Raw).Trim()
if($hostWork -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$') {throw 'Unrecognized build directory'}
$record="$out/board_binary.txt"
if(-not (Test-Path $record)) {
    $install=ssh @sshArgs 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/tcs_speed_ac_XXXXXX"'
    if($LASTEXITCODE -or $install -notmatch '^/home/root/tcs_speed_ac_[A-Za-z0-9]+$') {throw 'Cannot allocate isolated board path'}
    ssh @sshArgs "cd $hostWork/build_resources && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$install/"
    if($LASTEXITCODE) {throw 'Board upload failed'}
    "$install/ps_central_admission" | Set-Content -Encoding ascii $record
}
$binary=(Get-Content $record -Raw).Trim()
if($binary -notmatch '^/home/root/tcs_speed_ac_[A-Za-z0-9]+/ps_central_admission$') {throw 'Unrecognized board directory'}
$expected=(Get-FileHash "$out/arm_resources/ps_central_admission").Hash.ToLowerInvariant()
$seen=ssh @sshArgs "ssh -o BatchMode=yes axu3egb 'sha256sum $binary'"
if($LASTEXITCODE -or $seen -notlike "$expected *") {throw 'Board binary does not match host copy'}
$logOutput=$out
if($ContactStudy -or $BendSeverity) { $logOutput=$study }
$seen | Add-Content -LiteralPath "$logOutput/board_binary_verify.log"
$project=Join-Path $out 'Blocks_speed'
$base='controller_architecture_study/results/central_gate_duration_20261209_001/Blocks_joint18'
if(-not (Test-Path "$project/Blocks.uproject")) {
    robocopy $base $project /E /XD Saved Intermediate DerivedDataCache /NJH /NJS /NFL /NDL /NP
    if($LASTEXITCODE -ge 8){throw 'Isolated AirSim copy failed'}
}
$dll='Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
$hash=(Get-FileHash "$project/$dll").Hash
if($hash -ne (Get-FileHash "$base/$dll").Hash) {throw 'Different contact-rated plugin'}
$hash | Set-Content -LiteralPath "$logOutput/plugin_hash.txt"
$flag=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/diagnostic_settings.json"' -f $project)
if($ContactStudy -or $BendSeverity) { $flag += (' -abslog="{0}/engine_contact.log"' -f $study) }
$sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flag
$sim.Id | Add-Content -LiteralPath "$logOutput/blocks_processes.log"
try {
    $ready=$null
    for($i=0;$i -lt 100;$i++) {
        $ready=netstat -ano -p tcp | Select-String (':41593\s+.*LISTENING\s+{0}\s*$' -f $sim.Id)
        if($ready){break}
        if($sim.HasExited){throw 'Isolated AirSim exited'}
        Start-Sleep -Milliseconds 500
    }
    if(-not $ready){throw 'Isolated AirSim readiness timeout'}
    if($ContactStudy -or $BendSeverity) {
        $more=@()
        if($RetryTechnical){$more+=@('--retry-technical')}
        if($BendSeverity){$more+=@('--bend-severity')}
        & $Python -u -m controller_architecture_study.airsim_command_timing.speed_contact_run run $study --binary $binary @more
    } else {
        & $Python -u -m controller_architecture_study.airsim_command_timing.speed_ac_study run $study --binary $binary --blocks $project
    }
    if($LASTEXITCODE){throw 'Three-speed run failed. Retain its evidence.'}
} finally {
    if(-not $sim.HasExited){Stop-Process -InputObject $sim}
}
