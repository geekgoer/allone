param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=(Split-Path -Leaf $out)+'_replay'
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$mod='controller_architecture_study.airsim_command_timing.recovery_device_replay'
$limit=(Get-Date).AddHours(4)
while(!(Test-Path "$out/campaign.exit") -or (Test-Path $lock) -or
      (netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING')){
    if((Get-Date) -gt $limit){throw 'Flight campaign did not free the board'}
    Start-Sleep -Seconds 25
}
$root="$out/capacity/replay"
& $py -m $mod freeze $root --source "$out/development"
if($LASTEXITCODE){throw 'Could not freeze device inputs'}
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try {
    @{token=$token;branch='main';output=$out.Replace('\','/');purpose='Recovery slack real-input device replay';
      started=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath "$lock/owner.json"
    Get-ChildItem $root -Directory -Filter 'pool*' | ForEach-Object {
        & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output $_.FullName -BindAddress 192.168.125.1 -RouteBScheduler
    }
    & $py -m $mod audit $root
    if($LASTEXITCODE){throw 'Device replay audit failed'}
    '0'|Set-Content "$out/capacity/replay.exit"
} finally {
    if(Test-Path "$lock/owner.json"){
        $owner=Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json
        if($owner.token -eq $token -and $owner.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
