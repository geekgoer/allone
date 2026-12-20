param([Parameter(Mandatory=$true)][string]$Output,[Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$dest=New-Item -ItemType Directory -Path $Destination
$b='controller_architecture_study.tier3_review'
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$teacher='D:/anaconda/python.exe'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH=(Resolve-Path -LiteralPath 'controller_architecture_study/vendor/convex_qp').Path
function RunPython([string]$module,[string[]]$options){
    & $py -B -m "$b.$module" @options
    if($LASTEXITCODE){throw "Recheck failed at $module"}
}
& $teacher -B -m "$b.pilot_offline" label --out $root --dest "$dest/teacher"
if($LASTEXITCODE){throw 'Offline historical teacher rebuild failed'}
RunPython pilot_offline @('score','--out',$root,'--dest',"$dest/offline",'--labels',"$dest/teacher/labels.json")
RunPython pilot_flight @('audit','technical','--out',$root,'--dest',"$dest/first_technical")
RunPython pilot_flight @('audit','technical','--out',"$root/v2",'--dest',"$dest/technical")
foreach($stage in 'model','timing'){
    RunPython pilot_flight @('audit',$stage,'--out',$root,'--dest',"$dest")
}
RunPython pilot_shadow @('--out',$root,'--dest',"$dest/shadow")
if(Test-Path "$root/flight_inputs/device/measurements.csv"){
    RunPython pilot_followup @('score','--out',$root,'--dest',"$dest/flight_inputs")
}
RunPython pilot_summary @('--source',"$dest")
& $teacher -B -m "$b.pilot_figures" --source $dest --dest "$dest/figures"
if($LASTEXITCODE){throw 'Figure rebuild failed'}
