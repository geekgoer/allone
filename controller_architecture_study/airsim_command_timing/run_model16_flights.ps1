param([Parameter(Mandatory=$true)][string]$Output,
      [ValidatePattern('^(_[a-zA-Z0-9]+)?$')][string]$AttemptSuffix='',
      [switch]$ViaNat)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$end=(Get-Date).AddMinutes(36)
$pidDevice=[int](Get-Content -LiteralPath "$out/device.pid")
while((Get-Date) -lt $end -and (Get-Process -Id $pidDevice -ErrorAction SilentlyContinue)) {Start-Sleep -Seconds 6}
if(Get-Process -Id $pidDevice -ErrorAction SilentlyContinue){throw 'Device sequence is still active'}
if(-not(Test-Path "$out/selected_load.json") -and -not(Test-Path "$out/boundary_search_complete.json")){
    throw 'Boundary sequence has no completed verdict'
}
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
function launch([int]$Size,[string]$Name,[string[]]$Flags){
    $dir="$out/$Name"
    New-Item -ItemType Directory -Force -Path "$dir/profile","$dir/runtime" | Out-Null
    if(-not(Test-Path "$dir/profile/profile.json")){
        Copy-Item -LiteralPath "$out/flight/profile/profile.json" -Destination "$dir/profile/profile.json"
    }
    if(-not(Test-Path "$dir/runtime/arm_resources/ps_central_admission")){
        Copy-Item -Recurse -Path "$out/runtime/*" -Destination "$dir/runtime"
    }
    & $py -m controller_architecture_study.airsim_command_timing.model16_flights $dir $Size @Flags
    if($LASTEXITCODE){throw "Cannot freeze $Name"}
    $launch=Join-Path $PSScriptRoot 'run_large_pool.ps1'
    $transport=@()
    if(-not $ViaNat){$transport+= '-VitisBridge'}
    & pwsh -NoProfile -File $launch -Output $dir -Stage six-rate16 @transport 2>&1 |
        Tee-Object -FilePath "$dir/launch.log" -Append
    $code=$LASTEXITCODE
    "$code" | Set-Content -LiteralPath "$dir/run_exit_code.txt"
    if($code){throw "Flight infrastructure exited $code in $dir"}
}
function qualified([int]$Size,[string]$Name){
    $record="$out/$Name/base_$Size/measurement.json"
    if(-not (Test-Path -LiteralPath $record)){return $false}
    $r=Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
    return $r.finished -and $r.timing
}
$selected=if(Test-Path "$out/selected_load.json"){
    (Get-Content -Raw "$out/selected_load.json" | ConvertFrom-Json).size
}else{0}
if(-not(qualified 24 'flight')){launch 24 'flight' @('--anchor')}
if(-not(qualified 24 'flight')){exit 0}
$largest=24
if($selected -gt 32){
    $anchor="flight_anchor32$AttemptSuffix"
    if(-not(qualified 32 $anchor)){launch 32 $anchor @('--anchor')}
    if(qualified 32 $anchor){$largest=32}
}
if($selected -gt 24 -and ($selected -le 32 -or $largest -eq 32)){
    $target="flight_boundary$AttemptSuffix"
    launch $selected $target @()
    $dev="$out/$target/development_gate.json"
    if((Test-Path -LiteralPath $dev) -and (Get-Content -Raw -LiteralPath $dev | ConvertFrom-Json).eligible){exit 0}
    if($selected -gt 40){
        $anchor="flight_anchor40$AttemptSuffix"
        launch 40 $anchor @('--anchor')
        if(qualified 40 $anchor){$largest=40}
    }
}
launch $largest "flight_diagnostic$largest$AttemptSuffix" @('--diagnostic')
