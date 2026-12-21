param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$modules='controller_architecture_study.airsim_command_timing'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:PYTHONIOENCODING='utf-8'
$frozen=@(Import-Csv "$root/freeze/formal_positions.csv")
$registered=@(Get-ChildItem -File -Filter '*.json' -LiteralPath "$root/formal/positions" | ForEach-Object {
    Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json
})
if($frozen.Count -ne $registered.Count -or $registered.state -contains 'started'){
    throw 'Formal registration is incomplete. Resume the formal batch first.'
}
if(!(Test-Path "$root/analysis/formal/summary.json")){throw 'Wait for the formal audit'}
if(!(Test-Path "$root/recovery/gate3_freeze.json")){
    & $py -B -m "$modules.contact48_plan" recovery --out $root
    if($LASTEXITCODE){throw 'Recovery freeze failed'}
}
if(Test-Path "$root/recovery/gate3_freeze.json"){
    try { & "$PSScriptRoot/run_parallel48.ps1" -Output $root -Stages recovery } catch {
        $_ | Out-String | Set-Content "$root/runtime/recovery_launcher_error.txt"
    }
    & $py -B -m "$modules.contact48_audit" recovery --out $root
    if($LASTEXITCODE){throw 'Recovery audit failed'}
}
if(Test-Path "$root/phase_matched/gate3_freeze.json"){
    try { & "$PSScriptRoot/run_parallel48.ps1" -Output $root -Stages phase_matched } catch {
        $_ | Out-String | Set-Content "$root/runtime/phase_matched_launcher_error.txt"
    }
    & $py -B -m "$modules.contact48_audit" phase_matched --out $root
    if($LASTEXITCODE){throw 'Phase-matched audit failed'}
}
& $py -B -m "$modules.contact48_dispatch" --out $root
if($LASTEXITCODE){throw 'Could not recheck the previously frozen dispatch gate'}
& $py -B -m "$modules.contact48_history" --out $root
if($LASTEXITCODE){throw 'Could not recheck the historical device logs'}
& $py -B -m unittest "$modules.contact48_test" -v
if($LASTEXITCODE){throw 'Regression checks failed'}
& 'D:/anaconda/python.exe' -B -m "$modules.contact48_figures" --out $root
if($LASTEXITCODE){throw 'Figure generation failed'}
$target="$root/recheck_"+(Get-Date -Format 'yyyyMMdd_HHmmss')
& $py -B -m "$modules.contact48_reproduce" --out $root --dest $target
if($LASTEXITCODE){throw 'Offline recompute failed'}
