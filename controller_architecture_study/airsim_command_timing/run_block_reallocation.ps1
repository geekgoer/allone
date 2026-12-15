param([Parameter(Mandatory=$true)][string]$Output,[switch]$Resume)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=Split-Path -Leaf $out
$fly=Join-Path $PSScriptRoot 'run_gate3_timing.ps1'

function Invoke-Plan([string]$Action,[string]$Path=$out) {
    & $python -m controller_architecture_study.airsim_command_timing.block_reallocation $Action $Path
    if($LASTEXITCODE){throw "Failed to prepare $Action"}
}
function Invoke-Audit([string]$Phase) {
    & $python -m controller_architecture_study.airsim_command_timing.block_reallocation_audit audit "$out/$Phase" --output "$out/analysis/$Phase"
    if($LASTEXITCODE){throw "Offline audit failed for $Phase"}
}
function Wait-Development {
    $started=(Get-Date)
    while($true) {
        $p=@(Get-ChildItem "$out/development/positions" -Filter '*.json' -ErrorAction SilentlyContinue)
        $running=@($p | Where-Object {(Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json).state -eq 'started'})
        if($p.Count -eq 48 -and !$running.Count -and !(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){break}
        if((Get-Date)-$started -gt [TimeSpan]::FromHours(2)){throw '48-position development batch incomplete'}
        Start-Sleep -Seconds 25
    }
}
try {
    if(!$Resume){
        Invoke-Plan prepare
        & $fly -Output $out -Stage technical,development -BlockReallocation
    }
    Wait-Development
    Invoke-Audit technical
    Invoke-Audit development
    if(!(Test-Path -LiteralPath "$out/audit/historical.json")){
        & $python -m controller_architecture_study.airsim_command_timing.block_reallocation_audit historical "$out/audit"
        if($LASTEXITCODE){throw 'Failed to reproduce prior logs'}
    }
    if(!(Test-Path -LiteralPath "$out/capacity/capacity_screen.json")){Invoke-Plan capacity "$out/capacity"}
    Invoke-Plan technical-supplement
    if(@(Get-ChildItem "$out/extension/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count -lt 2){
        & $fly -Output $out -Stage extension -BlockReallocation
    }
    Invoke-Audit extension
    $hostDir=(Get-Content "$out/runtime/build_host_path.txt" -Raw).Trim()
    $binary=(Get-Content "$out/runtime/board_binary.txt" -Raw).Trim()
    $boardDir=$binary.Substring(0,$binary.LastIndexOf('/'))
    if($hostDir -match '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$' -and
       $boardDir -match '^/home/root/route_b_sched_block_[A-Za-z0-9]+$'){
        $hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=5','vitis-vm')
        ssh @hop "test -x $hostDir/block_calendar_test_arm && scp -p -o BatchMode=yes $hostDir/block_calendar_test_arm axu3egb:$boardDir/ && ssh -o BatchMode=yes axu3egb '$boardDir/block_calendar_test_arm'" |
            Tee-Object -FilePath "$out/runtime/block_calendar_test_board.log"
        if($LASTEXITCODE){Write-Warning 'Board calendar regression unavailable. Host output is retained.'}
    }
    Invoke-Plan replication
    & $fly -Output $out -Stage replication -BlockReallocation
    Invoke-Audit replication
    Invoke-Plan effects
    try {
        & $python -m controller_architecture_study.airsim_command_timing.block_capacity_replay freeze $out
        if($LASTEXITCODE){throw 'Cannot generate real-input device replay'}
        foreach($pool in 1,2){
            & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output "$out/capacity/device_replay/pool$pool" -BindAddress 192.168.125.1 -RouteBScheduler
        }
        & $python -m controller_architecture_study.airsim_command_timing.block_capacity_replay audit "$out/capacity/device_replay"
        if($LASTEXITCODE){throw 'Device replay recomputation failed'}
    } catch {
        $_ | Out-String | Set-Content "$out/capacity/device_replay_error.txt"
        Write-Warning 'Device replay incomplete. Continue with separately admitted flight tables.'
    }
    Invoke-Plan preflight
    & $fly -Output $out -Stage preflight -BlockReallocation
    Invoke-Audit preflight
    $pre=Get-Content "$out/analysis/preflight/block_audit.json" -Raw | ConvertFrom-Json
    foreach($arm in ($pre.runs.arm | Sort-Object -Unique)){
        if(!($pre.runs | Where-Object {$_.arm -eq $arm -and $_.finished -and $_.timing})){throw "No deployable preflight for $arm"}
    }
    Invoke-Plan formal
    & $fly -Output $out -Stage formal -BlockReallocation
    Invoke-Audit formal
    '0' | Set-Content -LiteralPath "$out/campaign.exit"
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $owner=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($owner.token -eq $token -and $owner.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1 -and
           !(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
