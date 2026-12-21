param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$m='controller_architecture_study.airsim_command_timing'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:PYTHONIOENCODING='utf-8'
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
if(Test-Path $lock){throw 'An existing lease owns the board'}
if(!(Test-Path "$root/formal/gate3_freeze.json")){
    & $py -B -u -m "$m.contact48_audit" development --out $root
    if($LASTEXITCODE){throw 'Development audit failed'}
    & $py -B -u -m "$m.contact48_plan" formal --out $root
    if($LASTEXITCODE){throw 'Main lineup was not frozen'}
}
try {
    & "$PSScriptRoot/run_parallel48.ps1" -Output $root -Stages formal
} finally {
    & $py -B -u -m "$m.contact48_audit" formal --out $root
    if($LASTEXITCODE){throw 'Could not audit the preserved formal logs'}
}
