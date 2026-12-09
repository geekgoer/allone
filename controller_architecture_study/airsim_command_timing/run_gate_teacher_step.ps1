param([Parameter(Mandatory=$true)][string]$Output,
      [int]$Attempt=1,
      [string]$Block,
      [string]$Python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$source=(Resolve-Path -LiteralPath $Output).Path
$out=$source
if($Attempt -gt 1) {
    $out=Join-Path $source ('teacher_diagnostic_{0:00}' -f $Attempt)
    New-Item -ItemType Directory $out | Out-Null
}
if (netstat -ano -p tcp | Select-String ':41595\s+.*LISTENING') { throw 'AirSim 41595 occupied.' }
$src=Join-Path $source 'Blocks_joint18'
$project=Join-Path $out 'Blocks_step'
if (Test-Path -LiteralPath $project) { throw 'Existing diagnostic first run; preserve the directory.' }
robocopy $src $project /E /XD Saved Intermediate DerivedDataCache /NJH /NJS /NFL /NDL /NP
if ($LASTEXITCODE -ge 8) { throw 'Could not copy isolated Blocks project.' }
$config=Get-Content -Raw -LiteralPath "$project/diagnostic_settings.json" | ConvertFrom-Json -AsHashtable
$config.ApiServerPort=41595
$config.ClockType='SteppableClock'
$config.ClockSpeed=1
$config.Vehicles=@{Drone2=$config.Vehicles.Drone2}
$config | ConvertTo-Json -Depth 12 | Set-Content -Encoding ascii -LiteralPath "$project/step_settings.json"
$flags=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/step_settings.json"' -f $project)
$sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flags
$sim.Id | Set-Content -Encoding ascii -LiteralPath "$out/step_process.txt"
try {
    $ready=$null
    for($i=0;$i -lt 50;$i++) {
        $ready=netstat -ano -p tcp | Select-String (':41595\s+.*LISTENING\s+{0}\s*$' -f $sim.Id)
        if($ready) { break }
        if($sim.HasExited) { throw 'Diagnostic Blocks exited.' }
        Start-Sleep -Milliseconds 700
    }
    if(-not $ready) { throw 'Diagnostic Blocks readiness timeout.' }
    $blockArg=@()
    if($Block) { $blockArg=@('--block',$Block) }
    & $Python -u -m controller_architecture_study.airsim_command_timing.gate_duration_teacher step $source --attempt $out @blockArg 2>> "$out/step_stderr.log" |
        Tee-Object -FilePath "$out/step_terminal.log"
    if($LASTEXITCODE -ne 0) { throw 'Teacher step runner error.' }
} finally {
    if(-not $sim.HasExited) { Stop-Process -InputObject $sim }
}
