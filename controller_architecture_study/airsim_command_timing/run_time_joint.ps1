param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('technical','development','formal')][string]$StartAt='technical')
$ErrorActionPreference='Stop'
if($PSVersionTable.PSVersion.Major -lt 7){throw 'Use PowerShell 7 for the two SSH hops'}
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$pkg='controller_architecture_study.airsim_command_timing'
$stages=@('technical','development','formal')
$first=[array]::IndexOf($stages,$StartAt)
try {
    foreach($stage in $stages[$first..($stages.Count-1)]){
        & $py -m "$pkg.time_joint_trials" $stage $out
        if($LASTEXITCODE){throw "Freeze failed for $stage"}
        & (Join-Path $PSScriptRoot 'run_gate3_timing.ps1') -Output $out -Stage $stage -RecoverySlack
        & $py -m "$pkg.time_joint_audit" $stage $out
        if($LASTEXITCODE){throw "Audit failed for $stage"}
        if($stage -eq 'technical'){
            $binary=(Get-Content "$out/runtime/board_binary.txt" -Raw).Trim()
            $hostDir=(Get-Content "$out/runtime/build_host_path.txt" -Raw).Trim()
            if($binary -notmatch '^/home/root/route_b_sched_slack_[A-Za-z0-9]+/ps_central_admission$' -or
               $hostDir -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$'){throw 'Unexpected private paths'}
            $boardDir=$binary.Substring(0,$binary.LastIndexOf('/'))
            ssh -o BatchMode=yes -b 192.168.125.1 vitis-vm "cd $hostDir && scp -p -o BatchMode=yes time_joint_arm axu3egb:$boardDir/ && ssh -o BatchMode=yes axu3egb '$boardDir/time_joint_arm'" |
                Tee-Object -FilePath "$out/runtime/arm_test.log"
            if($LASTEXITCODE){throw 'ARM regression failed'}
        }
    }
} finally {
    $lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
    if(Test-Path "$lock/owner.json"){
        $info=Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json
        if($info.token -eq (Split-Path -Leaf $out) -and $info.output -eq $out.Replace('\','/') -and
           @(Get-ChildItem -LiteralPath $lock -Force).Count -eq 1 -and
           !(netstat -ano -p tcp | Select-String ':41593\s+.*LISTENING')){
            Remove-Item -LiteralPath "$lock/owner.json"
            Remove-Item -LiteralPath $lock
        }
    }
}
& $py -m "$pkg.time_joint_audit" verify $out
if($LASTEXITCODE){throw 'Offline scoring failed'}
'0' | Set-Content -Encoding ascii "$out/campaign.exit"
