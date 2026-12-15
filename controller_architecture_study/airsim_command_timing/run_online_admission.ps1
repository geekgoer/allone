param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('technical','development','formal')][string]$StartAt='technical')
$ErrorActionPreference='Stop'
if($PSVersionTable.PSVersion.Major -lt 7){throw 'Run this batch with pwsh.exe so nested SSH quoting is preserved'}
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$mod='controller_architecture_study.airsim_command_timing'
& $py -c "from $mod.admission_trial_identity import failed_trial_fixture; failed_trial_fixture()"
if($LASTEXITCODE){throw 'Trial identity fixture failed'}
$flow=@('technical','development','formal')
$first=[Array]::IndexOf($flow,$StartAt)
if($first -gt 0 -and !(Test-Path "$out/runtime/online_arm_tests.log")){throw 'No prior ARM regression'}
for($i=0;$i -lt $first;$i++){
    if(!(Test-Path "$out/analysis/$($flow[$i])/online_audit.json")){throw "Requires completed $($flow[$i]) checks"}
}
try {
foreach($stage in $flow[$first..($flow.Count-1)]){
    & $py -m "$mod.online_admission_trials" $stage $out
    if($LASTEXITCODE){throw "Cannot freeze $stage"}
    & (Join-Path $PSScriptRoot 'run_gate3_timing.ps1') -Output $out -Stage $stage -RecoverySlack
    & $py -m "$mod.online_admission_audit" $stage $out
    if($LASTEXITCODE){throw "Cannot audit $stage"}
    if($stage -eq 'technical'){
        $runs=(Get-Content "$out/analysis/technical/online_audit.json" -Raw|ConvertFrom-Json).runs
        $transfer=$runs | Where-Object {$_.arm -eq 'transfer' -and $_.installed -and $_.received -and $_.donor_resumed -and !$_.disputed}
        if(!$transfer){throw 'Technical transfer must reach both flight controllers'}
        $bin=(Get-Content "$out/runtime/board_binary.txt" -Raw).Trim()
        if($bin -notmatch '^/home/root/route_b_sched_slack_[A-Za-z0-9]+/ps_central_admission$'){throw 'Wrong ARM binary path'}
        $checkpoint=$bin.Replace('/ps_central_admission','/online_admission_regression_arm')
        ssh -o BatchMode=yes -b 192.168.125.1 vitis-vm "ssh -o BatchMode=yes axu3egb '$checkpoint'" |
            Tee-Object -FilePath "$out/runtime/online_arm_tests.log"
        if($LASTEXITCODE){throw 'ARM transfer regression failed'}
    }
}
} finally {
    $lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
    $owner=Join-Path $lock 'owner.json'
    if(Test-Path -LiteralPath $owner){
        $data=Get-Content -LiteralPath $owner -Raw | ConvertFrom-Json
        if($data.token -eq (Split-Path -Leaf $out) -and $data.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1 -and
           !(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){
            Remove-Item -LiteralPath $owner
            Remove-Item -LiteralPath $lock
        }
    }
}
& (Join-Path $PSScriptRoot 'verify_online_admission.ps1') -Output $out
'0' | Set-Content -Encoding ascii "$out/campaign.exit"
