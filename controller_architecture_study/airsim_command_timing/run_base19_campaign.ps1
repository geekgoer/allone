param([Parameter(Mandatory=$true)][string]$Output,[switch]$VerifyOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
if(!$VerifyOnly){
    $development="$out/analysis/development/time_joint_audit.json"
    $stages=@(if(!(Test-Path -LiteralPath $development)){'development'})
    $stages+=@('guarded','calibrate','formal','equal')
    & "$PSScriptRoot/run_seven_trials.ps1" -Output $out -Base19 -Stages $stages
    try {
        & "$PSScriptRoot/run_time_joint_proof.ps1" -Output $out -Full
    } catch {
        $_ | Out-String | Set-Content -LiteralPath "$out/runtime/identity_replay_error.log"
        Write-Warning 'Independent flight recomputation continues after the device replay error.'
    }
}
foreach($phase in 'quality','development','guarded','calibrate','formal','equal'){
    if(!(Test-Path -LiteralPath "$out/$phase/gate3_freeze.json")){continue}
    & $py -c "import sys;from pathlib import Path;from ${pkg}.time_joint_audit import evaluate;evaluate(Path(sys.argv[1]),sys.argv[2],True)" $out $phase
    if($LASTEXITCODE){throw "Offline flight recomputation failed for $phase"}
}
foreach($phase in 'development','development2','formal'){
    if(!(Test-Path -LiteralPath "$out/segment_design/$phase/gate3_freeze.json")){continue}
    & $py -m "$pkg.base19_segment" audit --out "$out/segment_design" --stage $phase
    if($LASTEXITCODE){throw "Segment recomputation failed for $phase"}
}
& $py -m "$pkg.seven_trials" device-audit $out
if($LASTEXITCODE){throw 'Board cost recomputation failed'}
if(Test-Path -LiteralPath "$out/runner_proof_full/identity_buffered1.jsonl"){
    & $py -m "$pkg.time_joint_study" audit-proof $out --full
    if($LASTEXITCODE){throw 'DNN identity recomputation failed'}
}
& $py -m "$pkg.base19_trials" grid $out
if($LASTEXITCODE){throw 'Frozen-grid arithmetic failed'}
$old=Join-Path (Split-Path -Parent $out) 'central_45_seven_segment_20261216_001'
& $py -m "$pkg.base19_history" $old "$out/offline"
if($LASTEXITCODE){throw 'Previous-flight action and arrival replay failed'}
& 'D:/anaconda/python.exe' -m "$pkg.base19_report" $out
if($LASTEXITCODE){throw 'Report tables and figures could not be regenerated'}
$raw=@(foreach($phase in 'quality','development','guarded','calibrate','formal','equal','segment_design','device',
               'runtime','runner_proof_full','offline','plans'){
    if(Test-Path -LiteralPath "$out/$phase"){Get-ChildItem -LiteralPath "$out/$phase" -File -Recurse}
})
$raw | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{relative_path=$_.FullName.Substring($out.Length+1).Replace('\','/');
                      bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}
} | Export-Csv -LiteralPath "$out/raw_sha256.csv" -Encoding utf8
