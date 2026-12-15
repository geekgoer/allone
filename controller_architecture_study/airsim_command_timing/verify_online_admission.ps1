param([Parameter(Mandatory=$true)][string]$Output,[switch]$VerifiedScores)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$pkg='controller_architecture_study.airsim_command_timing'
$env:OPENBLAS_NUM_THREADS='1'
if(!$VerifiedScores){
    & 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe' -m "$pkg.online_admission_audit" verify $out
    if($LASTEXITCODE){throw 'Original result recomputation failed'}
}
$env:PYTHONPATH='D:/Python/Lib;D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Lib/site-packages;F:/Airsim/AirSim/PythonClient/.venv/Lib/site-packages'
& 'D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe' -m "$pkg.online_admission_figures" $out
if($LASTEXITCODE){throw 'Could not regenerate the study figures'}
$paths=@(foreach($stage in 'technical','development','formal','formal_before_guard','runtime'){
    $source=Join-Path $out $stage
    if(Test-Path -LiteralPath $source){Get-ChildItem -LiteralPath $source -File -Recurse}
})
$paths|Sort-Object FullName|ForEach-Object {
    [pscustomobject]@{relative_path=$_.FullName.Substring($out.Length+1).Replace('\','/');
        sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLowerInvariant();bytes=$_.Length}
}|Export-Csv -Encoding utf8 -LiteralPath "$out/audit/raw_sha256.csv"
