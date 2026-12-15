param([Parameter(Mandatory=$true)][string]$Output,[switch]$Wait)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$prior=(Resolve-Path -LiteralPath 'controller_architecture_study/results/central_45_block_reallocation_20261214_001').Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$plot='D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe'
$package='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
if($Wait){
    $limit=(Get-Date).AddHours(4)
    while(!(Test-Path "$out/campaign.exit") -or !(Test-Path "$out/capacity/replay.exit")){
        if((Get-Date) -gt $limit){throw 'Campaign or device replay did not finish'}
        Start-Sleep -Seconds 25
    }
}
$copy="$out/recompute"
& $py -m "$package.recovery_slack_audit" $prior "$copy/historical"
if($LASTEXITCODE){throw 'Historical audit failed'}
foreach($stage in 'technical','development','formal'){
    & $py -m "$package.recovery_slack_audit" "$out/$stage" "$copy/$stage"
    if($LASTEXITCODE){throw "Original command and continuity audit failed for $stage"}
    & $py -m "$package.block_reallocation_audit" verify-scores "$out/$stage" --output "$copy/$stage"
    if($LASTEXITCODE){throw "Original flight scores disagree for $stage"}
    "VERIFIED $stage"
}
& $py -m "$package.recovery_slack_audit" "$out/formal" "$copy/formal" --pair-gate-costs
if($LASTEXITCODE){throw 'Could not verify peer clearances and resource cost'}
if(Test-Path "$out/capacity/replay/replay_sources.json"){
    foreach($pool in Get-ChildItem "$out/capacity/replay" -Directory -Filter 'pool*'){
        $local=Join-Path "$copy/device" $pool.Name
        New-Item -ItemType Directory -Force $local | Out-Null
        Get-ChildItem $pool.FullName -File |
            Where-Object {$_.Name -eq 'raw237.bin' -or $_.Extension -in '.json','.jsonl'} |
            Copy-Item -Destination $local
    }
    & $py -m "$package.recovery_device_replay" audit "$copy/device"
    if($LASTEXITCODE){throw 'Device replay verification failed'}
}
$env:PYTHONPATH='D:/Python/Lib;D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Lib/site-packages;F:/Airsim/AirSim/PythonClient/.venv/Lib/site-packages'
& $plot -m "$package.recovery_slack_figures" $out
if($LASTEXITCODE){throw 'Figure generation failed'}
$root=Get-Item -LiteralPath $out
$paths=@(foreach($stage in 'technical','development','formal','capacity/replay','runtime'){
    Get-ChildItem -LiteralPath (Join-Path $out $stage) -File -Recurse -ErrorAction SilentlyContinue
})
$paths|Sort-Object FullName|ForEach-Object {
    [pscustomobject]@{relative_path=$_.FullName.Substring($root.FullName.Length+1).Replace('\','/');
        sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLowerInvariant(); bytes=$_.Length}
}|Export-Csv -NoTypeInformation -Encoding utf8 -LiteralPath "$out/audit/raw_sha256.csv"
'0'|Set-Content "$copy/verified.exit"
