param([Parameter(Mandatory=$true)][string]$Output,[string]$Technical='v2/technical',[switch]$FreezeOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$tech=(Resolve-Path -LiteralPath "$root/$Technical").Path
$runtime=Join-Path (Split-Path -Parent $tech) 'runtime'
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$audit="$root/analysis/technical"
& $python -B -m controller_architecture_study.tier3_review.pilot_flight audit technical --out (Split-Path -Parent $tech) --dest $audit
if($LASTEXITCODE){throw 'Raw technical records could not be checked'}
$t=@(Import-Csv "$audit/technical_trials.csv")
$a=@(Import-Csv "$audit/technical_aircraft.csv")
if($t.Count -ne 3 -or $a.Count -ne 9 -or ($t|Where-Object { $_.unknown -ne '0' -or $_.version_issue -ne '0' })){
    throw 'Three-aircraft technical records not complete, keep first attempts'
}
$bad=@($a|Where-Object { $_.flight_role -eq 'fixed25' -and ([int]$_.ordered_gates -lt 2 -or [double]$_.max_gap_ms -gt 250) })
$base=if($bad.Count){19}else{25}
if($base -eq 19 -and ($a|Where-Object { $_.flight_role -eq 'fixed19' -and ([int]$_.ordered_gates -lt 2 -or [double]$_.max_gap_ms -gt 250) })){
    throw 'Both background controllers failed technical continuity'
}
@{background=$base;technical=$Technical;three_complete=$true;trigger_bad_25=$bad.Count} |
    ConvertTo-Json | Set-Content "$root/runtime/background.json"
foreach($stage in 'model','timing') {
    if(!(Test-Path "$root/$stage/gate3_freeze.json")){
        & $python -B -m controller_architecture_study.tier3_review.pilot_flight freeze $stage --out $root --runtime $runtime --background $base
        if($LASTEXITCODE){throw "Cannot freeze $stage"}
    }
}
if(!$FreezeOnly){
    & "$PSScriptRoot/../airsim_command_timing/run_parallel48.ps1" -Output $root -Stages model,timing
}
