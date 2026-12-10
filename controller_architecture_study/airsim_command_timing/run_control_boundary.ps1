param([Parameter(Mandatory=$true)][string]$Output,
      [string]$Attempt,
      [ValidateSet('baseline','grid','all')][string]$Stage='all',
      [switch]$Resume,
      [switch]$SweepOnly,
      [string]$Python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
if (netstat -ano -p tcp | Select-String ':41595\s+.*LISTENING') { throw 'AirSim port 41595 occupied.' }
$source='controller_architecture_study/results/central_gate_duration_20261209_001/Blocks_joint18'
$project=Join-Path $out 'Blocks_boundary'
if (-not (Test-Path -LiteralPath $project)) {
    robocopy $source $project /E /XD Saved Intermediate DerivedDataCache /NJH /NJS /NFL /NDL /NP
    if ($LASTEXITCODE -ge 8) { throw 'Could not copy isolated Blocks project.' }
}
$sub='Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
if ((Get-FileHash "$source/$sub").Hash -ne (Get-FileHash "$project/$sub").Hash) { throw 'AirSim DLL differs from frozen gate-contact build.' }
$config=Get-Content -Raw -LiteralPath "$project/diagnostic_settings.json" | ConvertFrom-Json -AsHashtable
$config.ApiServerPort=41595
$config.LocalHostIp='127.0.0.1'
$config.ClockType='SteppableClock'
$config.ClockSpeed=1
$config.Vehicles=@{Drone2=$config.Vehicles.Drone2}
$config | ConvertTo-Json -Depth 12 | Set-Content -Encoding ascii -LiteralPath "$project/step_settings.json"
$flags=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/step_settings.json"' -f $project)
$sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flags
$sim.Id | Add-Content -Encoding ascii -LiteralPath "$out/launch_processes.txt"
try {
    $ready=$null
    for($i=0;$i -lt 90;$i++) {
        $ready=netstat -ano -p tcp | Select-String (':41595\s+.*LISTENING\s+{0}\s*$' -f $sim.Id)
        if($ready) { break }
        if($sim.HasExited) { throw 'Diagnostic Blocks exited.' }
        Start-Sleep -Milliseconds 500
    }
    if(-not $ready) { throw 'Diagnostic Blocks readiness timeout.' }
    $argsForStudy=@('--stage',$Stage)
    if($Attempt) { $argsForStudy+=@('--attempt',$Attempt) }
    if($Resume) { $argsForStudy+='--resume' }
    if($SweepOnly) {
        $sweepArgs=@('--sweep')
        if($Attempt) { $sweepArgs+=@('--attempt',$Attempt) }
        & $Python -u -m controller_architecture_study.airsim_command_timing.control_boundary_geometry $out @sweepArgs
    } else {
        & $Python -u -m controller_architecture_study.airsim_command_timing.control_boundary_study $out @argsForStudy
    }
    if($LASTEXITCODE -ne 0) { throw 'Boundary study failed. Retain this run and terminal output.' }
} finally {
    if(-not $sim.HasExited) { Stop-Process -InputObject $sim }
}
