param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('technical','development','replication','preflight','formal','extension')][string[]]$Stage=@('technical','development'),
      [switch]$ContinueCampaign,
      [switch]$BlockReallocation,
      [switch]$RecoverySlack,
      [switch]$Handoff)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=Split-Path -Leaf $out
$hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=5','vitis-vm')
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
function Invoke-Audit([string]$Mode,[string]$Phase) {
    & $python -m controller_architecture_study.airsim_command_timing.gate3_timing_audit $Mode "$out/$Phase" --output "$out/analysis/$Phase"
    if($LASTEXITCODE){throw "Cannot audit $Phase"}
}
function Invoke-Freeze([string]$Phase) {
    & $python -m controller_architecture_study.airsim_command_timing.gate3_timing $Phase $out
    if($LASTEXITCODE){throw "Cannot prepare $Phase"}
}
if($ContinueCampaign){
    if(!(Test-Path -LiteralPath "$out/technical_acceptance.json")){throw 'Technical verification is incomplete'}
    $end=(Get-Date).AddHours(3)
    while($true){
        $positions=@(Get-ChildItem -LiteralPath "$out/development/positions" -Filter '*.json' -ErrorAction SilentlyContinue)
        $running=@($positions | Where-Object {(Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json).state -eq 'started'})
        $port=netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING'
        if($positions.Count -eq 60 -and !$running.Count -and !$port){break}
        if((Get-Date) -gt $end){throw 'Development completion marker is missing'}
        Start-Sleep -Seconds 20
    }
    Invoke-Audit actions development
    Invoke-Freeze replication
    $flow=@('replication','extension','preflight','formal')
} else { $flow=$Stage }
if (!(Test-Path -LiteralPath $lock)) {
    New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
    @{token=$token;branch='main';output=$out.Replace('\','/');purpose='Gate 3 equal-count route and flight timing';
      started=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath "$lock/owner.json"
}
$owner=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
if($owner.token -ne $token -or $owner.output -ne $out.Replace('\','/')){throw 'Shared resource owned by another campaign'}
try {
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim port occupied'}
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; df -k /; netstat -anu"'
    if($LASTEXITCODE -or $status -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments|capacity_replay'){throw 'Board unavailable or occupied'}
    $status | Set-Content -Encoding utf8 -LiteralPath "$rt/board_preflight.log"
    $space=$status | Select-String '^/dev/root\s+\d+\s+\d+\s+(\d+)'
    if(!$space -or [long]$space.Matches[0].Groups[1].Value -lt 512000){throw 'Board root has less than 500 MiB available'}
    if(!(Test-Path -LiteralPath "$rt/board_binary.txt")){
        $hostDir=(Get-Content -LiteralPath "$rt/build_host_path.txt" -Raw).Trim()
        if($hostDir -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$'){throw 'Unexpected Vitis build directory'}
        $prefix=if($RecoverySlack){'slack'}elseif($BlockReallocation){'block'}else{'gate3'}
        $boardDir=(ssh @hop "ssh -o BatchMode=yes axu3egb 'mktemp -d /home/root/route_b_sched_${prefix}_XXXXXX'").Trim()
        if($LASTEXITCODE -or $boardDir -notmatch "^/home/root/route_b_sched_${prefix}_[A-Za-z0-9]+$"){throw 'Unexpected board path'}
        ssh @hop "cd $hostDir/build_resources && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes ps_central_admission axu3egb:$boardDir/"
        if($LASTEXITCODE){throw 'Board deployment failed'}
        "$boardDir/ps_central_admission" | Set-Content -LiteralPath "$rt/board_binary.txt" -Encoding ascii
    }
    foreach($phase in $flow){
        if($ContinueCampaign -and $phase -in 'extension','preflight','formal'){
            Invoke-Freeze $phase
            if($phase -eq 'extension' -and !(Test-Path -LiteralPath "$out/extension/gate3_freeze.json")){continue}
        }
        $folder="$out/$phase"
        if(!(Test-Path -LiteralPath "$folder/gate3_freeze.json")){throw "No frozen plan in $folder"}
        if(!(Test-Path -LiteralPath "$folder/runtime/arm_resources")){
            Copy-Item -LiteralPath "$rt/arm_resources" -Destination "$folder/runtime" -Recurse
            Copy-Item -LiteralPath "$rt/board_binary.txt" -Destination "$folder/runtime"
        }
        & (Join-Path $PSScriptRoot 'run_large_pool.ps1') -Output $folder -Stage six-gate-risk
        if($phase -eq 'technical' -and !$BlockReallocation -and !$RecoverySlack){
            & $python -m controller_architecture_study.airsim_command_timing.gate3_timing verify-technical $out
            if($LASTEXITCODE){throw 'Do not proceed before technical acceptance'}
        }
        if($ContinueCampaign -and $phase -in 'replication','extension'){
            Invoke-Audit actions $phase
            Invoke-Freeze effect-table
        }
        if($ContinueCampaign -and $phase -in 'preflight','formal'){
            Invoke-Audit fleet $phase
            $audit=Get-Content -LiteralPath "$out/analysis/$phase/fleet_summary.json" -Raw | ConvertFrom-Json
            if($phase -eq 'preflight'){
                $results=$audit.runs.PSObject.Properties.Value
                if(!($results | Where-Object {$_.arm -eq 'Aeq' -and $_.finished -and $_.timing}) -or
                   !($results | Where-Object {$_.arm -eq 'B' -and $_.finished -and $_.timing}) -or
                   !($results | Where-Object {$_.arm -eq 'C4-T' -and $_.finished -and $_.timing})){
                    throw 'One of the core deployment paths has no complete preflight'
                }
            }
        }
    }
    if($ContinueCampaign){'0' | Set-Content -LiteralPath "$out/campaign.exit"}
} finally {
    if($Handoff -and (Test-Path -LiteralPath "$lock/owner.json")){
        $current=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
        if($current.token -eq $token -and $current.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
