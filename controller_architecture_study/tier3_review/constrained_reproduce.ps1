param([Parameter(Mandatory=$true)][string]$Output,[Parameter(Mandatory=$true)][string]$Destination,
      [switch]$HistoryOnly,[switch]$Finish)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
if($HistoryOnly -and $Finish){throw 'Choose one phase'}
if($Finish){
    $dest=(Resolve-Path -LiteralPath $Destination).Path
    if(!(Test-Path "$dest/extended/phase_inventory.csv")){throw 'Historical phase has not completed'}
}else{
    if(Test-Path -LiteralPath $Destination){throw 'Use a new recheck directory'}
    $dest=(New-Item -ItemType Directory -Path $Destination).FullName
}
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$plots='D:/anaconda/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
function RunPython([string]$module,[string[]]$options,[string]$exe=$python){
    & $exe -B -m "controller_architecture_study.tier3_review.$module" @options
    if($LASTEXITCODE){throw "Recompute failed in $module"}
}
if(!$Finish){
    RunPython constrained_priors @('--out',$root,'--dest',"$dest/priors")
    RunPython constrained_replay @('--out',$root,'--dest',"$dest/replay")
    RunPython constrained_extended @('--out',$root,'--replay',"$dest/replay",'--dest',"$dest/extended")
}
if($HistoryOnly){return}
RunPython constrained_flight @('audit','--out',$root,'--dest',"$dest/flight")
RunPython constrained_summary @('--out',$root,'--audit',"$dest/flight",'--dest',"$dest/flight")
RunPython constrained_device @('audit','--out',$root,'--dest',"$dest/device")
if(Test-Path "$root/replay_diagnostic/raw.jsonl"){
    RunPython constrained_device @('audit','--out',$root,'--folder',"$root/replay_diagnostic",'--dest',"$dest/diagnostic")
}
if(Test-Path "$root/replay_costs/raw.jsonl"){
    RunPython constrained_device @('audit','--out',$root,'--folder',"$root/replay_costs",'--dest',"$dest/costs")
}
RunPython constrained_policy @('shadow','--out',$root,'--audit',"$dest/flight",'--replay',"$dest/replay",'--dest',"$dest/policy")
if(Test-Path "$root/live_build/live_switch_check/positions"){
    RunPython constrained_live_check @('audit',"$root/live_build",'--dest',"$dest/policy")
}
RunPython constrained_figures @('--out',$root,'--audit',"$dest/flight",'--replay',"$dest/replay",
    '--device',"$dest/device",'--dest',"$dest/figures") $plots
$map=@{priors='analysis/priors';replay='replay_revised';extended='replay_extended';
      flight='analysis';device='replay/device';diagnostic='replay_diagnostic';costs='replay_costs';policy='policy'}
$separator=[IO.Path]::DirectorySeparatorChar
Get-ChildItem -File -Recurse -LiteralPath $dest | ForEach-Object {
    $rel=$_.FullName.Substring($dest.Length+1)
    $top=$rel.Split($separator)[0]
    if($map.ContainsKey($top)){
        $part=$rel.Substring($top.Length+1)
        $original=Join-Path (Join-Path $root $map[$top]) $part
        $hash=(Get-FileHash -LiteralPath $_.FullName).Hash
        [pscustomobject]@{file=$rel;sha256=$hash;matches=(Test-Path -LiteralPath $original) -and
            ((Get-FileHash -LiteralPath $original).Hash -eq $hash)}
    }
} | Export-Csv "$dest/recheck_hashes.csv" -Encoding utf8
Get-ChildItem -File -Recurse -LiteralPath $root | Where-Object {
    $rel=$_.FullName.Substring($root.Length+1)
    $top=$rel.Split($separator)[0]
    if($top -match '^(tech_fixed|develop_fixed|holdout_fixed|reference_fixed|reference_fixed_recovery|late_state|freeze|replay_diagnostic|replay_costs)$'){return $true}
    if($top -eq 'replay' -and $rel -match 'device[\\/]'){return $true}
    if($top -eq 'live_build' -and $rel -match 'live_switch_check[\\/]'){return $true}
    if($top -eq 'runtime' -and $_.Extension -in '.json','.log','.txt','.sha256'){return $true}
    return $false
} | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{file=$_.FullName.Substring($root.Length+1);bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash}
} | Export-Csv "$dest/raw_manifest.csv" -Encoding utf8
