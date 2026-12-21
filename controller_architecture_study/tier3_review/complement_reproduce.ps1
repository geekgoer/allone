param([Parameter(Mandatory=$true)][string]$Output,[Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
if(Test-Path -LiteralPath $Destination){throw 'Use a new destination'}
$dest=(New-Item -ItemType Directory -Path $Destination).FullName
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$plots='D:/anaconda/python.exe'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
function RunPython([string]$module,[string[]]$options,[string]$python=$py) {
    & $python -B -m "controller_architecture_study.tier3_review.$module" --out $root @options
    if($LASTEXITCODE){throw "Recheck stopped in $module"}
}
RunPython complement_offline @('--dest',"$dest/offline")
$priorModulePath=$env:PYTHONPATH
try {
    $env:PYTHONPATH=(Resolve-Path -LiteralPath 'controller_architecture_study/vendor/convex_qp').Path
    RunPython complement_offline @('--dest',"$dest/offline",'--teacher-symmetry') $plots
} finally {
    $env:PYTHONPATH=$priorModulePath
}
RunPython complement_audit @('--dest',"$dest/flights")
RunPython complement_shadow @('--audit',"$dest/flights",'--dest',"$dest/shadow")
RunPython complement_figures @('--audit',"$dest/flights",'--dest',"$dest/figures") $plots
RunPython complement_summary @('--audit',"$dest/flights",'--dest',$dest)
$separator=[IO.Path]::DirectorySeparatorChar
$sources=Get-ChildItem -File -Recurse -LiteralPath $root | Where-Object {
    $pathParts=$_.FullName.Substring($root.Length+1).Split($separator)
    $top=$pathParts[0]
    $top -in 'freeze','switchcheck' -or $top -match '^(tech|screen|holdout|timing|rttech|dev|formal)(_|$)' -or
        ($top -like 'runtime*' -and $_.Extension -in '.csv','.json','.log','.sha256','.txt' -and
            ($pathParts.Count -eq 2 -or $pathParts[1] -like 'install*'))
}
$sources | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{file=$_.FullName.Substring($root.Length+1);bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash}
} | Export-Csv "$dest/raw_manifest.csv" -Encoding utf8
Get-ChildItem -File -Recurse -LiteralPath $dest | Where-Object {
    ($_.Name -eq 'summary.json' -or $_.Name -like '*_compared.csv' -or
    $_.FullName.Substring($dest.Length+1).Split($separator)[0] -in 'offline','flights','shadow') -and
    $_.Name -notlike '*_physical_positions.csv'
} | Sort-Object FullName | ForEach-Object {
    $rel=$_.FullName.Substring($dest.Length+1)
    $orig=Join-Path "$root/analysis" $rel
    [pscustomobject]@{file=$rel;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash;
        matches=(Test-Path -LiteralPath $orig) -and
            ((Get-FileHash -LiteralPath $_.FullName).Hash -eq (Get-FileHash -LiteralPath $orig).Hash)}
} | Export-Csv "$dest/recheck_hashes.csv" -Encoding utf8
