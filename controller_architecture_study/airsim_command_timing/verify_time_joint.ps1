param([Parameter(Mandatory=$true)][string]$Output,[switch]$VerifiedScores)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$pkg='controller_architecture_study.airsim_command_timing'
if(!$VerifiedScores){
    $py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
    & $py -m "$pkg.time_joint_audit" verify $out
    if($LASTEXITCODE){throw 'Original scoring recomputation failed'}
    & $py -m "$pkg.time_joint_study" calibrate $out
    if($LASTEXITCODE){throw 'Device replay recomputation failed'}
    if(Test-Path "$out/runner_proof/identity_buffered1.jsonl"){
        & $py -m "$pkg.time_joint_study" audit-proof $out
        if($LASTEXITCODE){throw 'Board output recomputation failed'}
    }
    if(Test-Path "$out/runner_proof_full/identity_buffered1.jsonl"){
        & $py -m "$pkg.time_joint_study" audit-proof $out --full
        if($LASTEXITCODE){throw 'Complete board output recomputation failed'}
    }
}
$env:PYTHONPATH='D:/Python/Lib;D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Lib/site-packages;F:/Airsim/AirSim/PythonClient/.venv/Lib/site-packages'
& 'D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe' -m "$pkg.time_joint_figures" $out
if($LASTEXITCODE){throw 'Figure generation failed'}
$paths=@(foreach($stage in 'device','runner_proof','runner_proof_full','technical','development','formal','runtime'){
    $dir=Join-Path $out $stage
    if(Test-Path $dir){Get-ChildItem -LiteralPath $dir -File -Recurse}
})
$paths | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{relative_path=$_.FullName.Substring($out.Length+1).Replace('\','/');
                      bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}
} | Export-Csv -LiteralPath "$out/audit/raw_sha256.csv" -Encoding utf8
