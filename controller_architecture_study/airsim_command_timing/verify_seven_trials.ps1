param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
foreach($phase in 'models','allocation','confirmation','segment_flights','development','development_dense','development_balanced','formal'){
    if(!(Test-Path -LiteralPath "$out/$phase/gate3_freeze.json")){continue}
    & $py -c "import sys;from pathlib import Path;from ${pkg}.time_joint_audit import evaluate;evaluate(Path(sys.argv[1]),sys.argv[2],True)" $out $phase
    if($LASTEXITCODE){throw "Recomputation failed for $phase"}
}
& $py -m "$pkg.seven_trials" device-audit $out
if($LASTEXITCODE){throw 'Seven-model replay does not match'}
& $py -m "$pkg.seven_segment.study" audit $out
if($LASTEXITCODE){throw 'Segment inputs do not match'}
if(Test-Path -LiteralPath "$out/segmentation/device_pairs.csv"){
    & $py -m "$pkg.seven_segment.study" pair-audit $out
    if($LASTEXITCODE){throw 'Segment pair replay does not match'}
}
if(Test-Path -LiteralPath "$out/segmentation/boundary_replay/device_pairs.csv"){
    & $py -m "$pkg.seven_segment.study" boundary-audit $out
    if($LASTEXITCODE){throw 'Segment deadline sensitivity does not match'}
}
if(Test-Path -LiteralPath "$out/runner_proof_full/identity_buffered1.jsonl"){
    & $py -m "$pkg.time_joint_study" audit-proof $out --full
    if($LASTEXITCODE){throw 'Kernel identity replay failed'}
}
if(Test-Path -LiteralPath "$out/segment_flights/gate3_freeze.json"){
    & $py -m "$pkg.seven_segment.study" flight-audit $out
    if($LASTEXITCODE){throw 'Segment flight audit failed'}
}
if(Test-Path -LiteralPath "$out/formal/gate3_freeze.json"){
    & $py -m "$pkg.seven_segment.seven_segment_replay" --out "$out/offline" --measured $out --new-flight
    if($LASTEXITCODE){throw 'Live arrival replay failed'}
}
& 'D:/anaconda/python.exe' -m "$pkg.seven_segment.figures" $out
if($LASTEXITCODE){throw 'Figure generation failed'}
$raw=@(foreach($phase in 'models','allocation','confirmation','segment_flights','development','development_dense','development_balanced','formal',
              'device','segmentation','runtime','runner_proof_full','startup_missing_calibration'){
    if(Test-Path -LiteralPath "$out/$phase"){Get-ChildItem -LiteralPath "$out/$phase" -File -Recurse}
})
$raw | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{relative_path=$_.FullName.Substring($out.Length+1).Replace('\','/');
                      bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}
} | Export-Csv -LiteralPath "$out/raw_sha256.csv" -Encoding utf8 -NoTypeInformation
