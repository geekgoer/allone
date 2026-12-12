param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$prior=Join-Path (Split-Path $out -Parent) 'central_24_admission_20261211_001/device'
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
function replay([string]$Stage,[int[]]$Sources,[int[]]$Sizes){
    & $py -m controller_architecture_study.airsim_command_timing.model16_capacity freeze $out --stage $Stage --source @Sources --sizes @Sizes
    if($LASTEXITCODE){throw "Could not freeze $Stage"}
    foreach($s in $Sources){
        $dir="$out/device_${Stage}_$s"
        foreach($f in 'capacity_replay','SHA256SUMS.txt','build_host.txt'){
            if(-not(Test-Path -LiteralPath "$dir/$f")){Copy-Item -LiteralPath "$prior/$f" -Destination "$dir/$f"}
        }
        $manifest=Get-Content -Raw "$dir/replay_freeze.json"|ConvertFrom-Json
        $codes=if(Test-Path "$dir/exit_codes.txt"){Get-Content -LiteralPath "$dir/exit_codes.txt"}
        $pending=$manifest.scenarios.psobject.Properties.Name|Where-Object {
            -not (Test-Path -LiteralPath "$dir/$_.jsonl") -or $codes -cnotcontains "$_ 0"
        }
        if(-not $pending){continue}
        & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output $dir -VitisBridge
        if($LASTEXITCODE){throw "Could not finish $Stage source $s"}
    }
    & $py -m controller_architecture_study.airsim_command_timing.model16_capacity audit $out
    if($LASTEXITCODE){throw "Could not audit $Stage"}
}
replay 'coarse' @(1) @(24,32,40,48)
$report=Get-Content -Raw "$out/capacity_audit.json" | ConvertFrom-Json
$lastPass=0
$upper=0
foreach($n in 24,32,40,48){
    $result=$report.device_coarse_1."n${n}_t90_phase90_buffered1"
    if($result.misses.device -gt 0 -and @($result.misses_by_second.psobject.Properties).Count -gt 1 -and $result.misses.busy_at_ready -gt 0){
        $upper=$n
        break
    }
    $lastPass=$n
}
if($upper -eq 0){$upper=52}
$lower=[Math]::Max(24,$lastPass)
for($n=$lower;$n -le $upper;$n++){
    $stage="boundary$n"
    $sources=if($n -in 24,32,40,48){@(2)}else{@(1,2)}
    replay $stage $sources @($n)
    $report=Get-Content -Raw "$out/capacity_audit.json" | ConvertFrom-Json
    $both=@(foreach($s in 1,2){
        $set=if($s -eq 1 -and $n -in 24,32,40,48){$report.device_coarse_1}else{$report."device_${stage}_$s"}
        [pscustomobject]@{fast=$set."n${n}_t90_phase90_buffered1";slow=$set."n${n}_t180_phase180_buffered1"}
    })
    $good=@($both|Where-Object {$null -ne $_.slow -and $_.slow.misses.device -eq 0 }).Count
    $busy=@($both|Where-Object {$null -ne $_.fast -and $_.fast.misses.device -gt 0 -and
                   @($_.fast.misses_by_second.psobject.Properties).Count -gt 1 -and $_.fast.misses.busy_at_ready -gt 0 }).Count
    [pscustomobject]@{size=$n; slow_ok=$good; fast_persistent_fail=$busy; rows=$both} |
        ConvertTo-Json -Depth 20 | Set-Content -LiteralPath "$out/boundary$n.json" -Encoding utf8
    if($good -eq 2 -and $busy -eq 2){
        [pscustomobject]@{size=$n; first_boundary_size=$lower; seconds=22.14; settle='two independent sources'} |
            ConvertTo-Json | Set-Content -LiteralPath "$out/selected_load.json" -Encoding utf8
        break
    }
}
if(-not(Test-Path "$out/selected_load.json")){
    [pscustomobject]@{size=$null; first_boundary_size=$lower; last_tested=$upper} |
        ConvertTo-Json | Set-Content -LiteralPath "$out/boundary_search_complete.json" -Encoding utf8
}
