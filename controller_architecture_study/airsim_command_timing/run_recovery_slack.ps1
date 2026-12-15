param([Parameter(Mandatory=$true)][string]$Output,[switch]$AfterTechnical,[switch]$ResumeFormal)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=Split-Path -Leaf $out
$fly=Join-Path $PSScriptRoot 'run_gate3_timing.ps1'
$module='controller_architecture_study.airsim_command_timing'

function Freeze([string]$Stage) {
    & $python -m "$module.recovery_slack_trials" $Stage $out
    if($LASTEXITCODE){throw "Cannot freeze $Stage"}
}
function Audit([string]$Stage) {
    & $python -m "$module.recovery_slack_audit" "$out/$Stage" "$out/analysis/$Stage"
    if($LASTEXITCODE){throw "Cannot audit $Stage"}
}
try {
    if($ResumeFormal){
        & $fly -Output $out -Stage formal -RecoverySlack
        Audit formal
        '0' | Set-Content -LiteralPath "$out/campaign.exit"
        return
    }
    if($AfterTechnical){
        $end=(Get-Date).AddMinutes(12)
        while(@(Get-ChildItem "$out/technical/positions" -Filter '*.json' -ErrorAction SilentlyContinue).Count -ne 4 -or
             (netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){
            if((Get-Date) -gt $end){throw 'Technical flights did not release AirSim'}
            Start-Sleep -Seconds 12
        }
    } else {
        Freeze technical
        & $fly -Output $out -Stage technical -RecoverySlack
    }
    Audit technical
    $value=Get-Content "$out/analysis/technical/audit.json" -Raw|ConvertFrom-Json
    if(!($value.runs | Where-Object {$_.id -eq 'tech_original' -and $_.finished -and $_.timing})){
        throw 'Technical reference failed, examine its first attempt'
    }
    if(!($value.runs | Where-Object {$_.id -eq 'tech_withdraw' -and $_.finished -and $_.timing -and $_.withdrawals -gt 0})){
        throw 'Technical withdrawal did not qualify'
    }
    $hostDir=(Get-Content "$out/runtime/build_host_path.txt" -Raw).Trim()
    $binary=(Get-Content "$out/runtime/board_binary.txt" -Raw).Trim()
    $boardDir=$binary.Substring(0,$binary.LastIndexOf('/'))
    if($hostDir -match '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$' -and
       $boardDir -match '^/home/root/route_b_sched_slack_[A-Za-z0-9]+$'){
        ssh -b 192.168.125.1 -o BatchMode=yes vitis-vm "cd $hostDir && scp -p -o BatchMode=yes recovery_slack_arm axu3egb:$boardDir/ && ssh -o BatchMode=yes axu3egb '$boardDir/recovery_slack_arm'" |
            Tee-Object -FilePath "$out/runtime/test_board.log"
        if($LASTEXITCODE){throw 'ARM calendar comparison failed'}
    }
    Freeze development
    & $fly -Output $out -Stage development -RecoverySlack
    Audit development
    Freeze formal
    & $fly -Output $out -Stage formal -RecoverySlack
    Audit formal
    '0' | Set-Content -LiteralPath "$out/campaign.exit"
} finally {
    if(Test-Path -LiteralPath "$lock/owner.json"){
        $owner=Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json
        if($owner.token -eq $token -and $owner.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1 -and
           !(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
