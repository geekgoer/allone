param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('preflight','all','midpoint','highspeed','sensitivity','board-screen')][string]$Action='all',
      [ValidateRange(1,6)][int]$Workers=3,
      [int]$BasePort=41610,
      [string]$Python='D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$source='controller_architecture_study/results/central_gate_duration_20261209_001/Blocks_joint18'
$assets='Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
$hash=(Get-FileHash "$source/$assets").Hash
$processes=@()
$ports=@()
try {
    for($i=0;$i -lt $Workers;$i++) {
        $port=$BasePort+$i
        if(netstat -ano -p tcp | Select-String (':{0}\s+.*LISTENING' -f $port)) { throw "AirSim port $port occupied." }
        $project=Join-Path $out "Blocks_$port"
        if(-not (Test-Path -LiteralPath $project)) {
            robocopy $source $project /E /XD Saved Intermediate DerivedDataCache /NJH /NJS /NFL /NDL /NP
            if($LASTEXITCODE -ge 8) { throw 'Copy of isolated AirSim failed.' }
        }
        if((Get-FileHash "$project/$assets").Hash -ne $hash) { throw 'Unexpected AirSim contact plugin.' }
        $config=Get-Content -Raw -LiteralPath "$project/diagnostic_settings.json" | ConvertFrom-Json -AsHashtable
        $config.ApiServerPort=$port
        $config.LocalHostIp='127.0.0.1'
        $config.ClockType='SteppableClock'
        $config.ClockSpeed=1
        $config.Vehicles=@{Drone2=$config.Vehicles.Drone2}
        $config | ConvertTo-Json -Depth 12 | Set-Content -Encoding ascii -LiteralPath "$project/settings.json"
        $flags=('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ForceLogFlush -ResX=640 -ResY=400 -settings="{0}/settings.json"' -f $project)
        $sim=Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flags
        $processes+=@($sim)
        $ports+=@($port)
        "$port $($sim.Id) $hash" | Add-Content -Encoding ascii -LiteralPath "$out/launch_processes.txt"
    }
    for($i=0;$i -lt $ports.Count;$i++) {
        $ready=$null
        for($j=0;$j -lt 120;$j++) {
            $ready=netstat -ano -p tcp | Select-String (':{0}\s+.*LISTENING\s+{1}\s*$' -f $ports[$i],$processes[$i].Id)
            if($ready) { break }
            if($processes[$i].HasExited) { throw 'Isolated AirSim exited.' }
            Start-Sleep -Milliseconds 500
        }
        if(-not $ready) { throw "AirSim port $($ports[$i]) not ready." }
    }
    & $Python -u -m controller_architecture_study.airsim_command_timing.q7_update_study $Action $out --ports @ports
    if($LASTEXITCODE -ne 0) { throw 'Q7 experiment stopped. Logs are retained.' }
} finally {
    foreach($sim in $processes) { if(-not $sim.HasExited) { Stop-Process -InputObject $sim } }
}
