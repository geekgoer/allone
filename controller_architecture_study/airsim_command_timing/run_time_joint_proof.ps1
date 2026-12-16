param([Parameter(Mandatory=$true)][string]$Output,[switch]$Full)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$pkg='controller_architecture_study.airsim_command_timing.time_joint_study'
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=(Split-Path -Leaf $out)+'_proof'
if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim is in use'}
$option=@(if($Full){'--full'})
$proof=if($Full){'runner_proof_full'}else{'runner_proof'}
& $py -m $pkg prepare-proof $out @option
if($LASTEXITCODE){throw 'Proof inputs failed'}
New-Item -ItemType Directory -Path $lock | Out-Null
@{token=$token;output=$out.Replace('\','/');purpose='Replay selected control outputs'} |
    ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
try {
    $rt="$out/runtime"
    $build=(Get-Content "$rt/build_host_path.txt" -Raw).Trim()
    $bin=(Get-Content "$rt/board_binary.txt" -Raw).Trim()
    $seven=Test-Path -LiteralPath "$rt/seven_profile.json"
    $buildPattern=if($seven){'^/tmp/route_b_seven_[A-Za-z0-9]+$'}else{'^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$'}
    $boardPattern=if($seven){'^/home/root/route_b_sched_seven_[A-Za-z0-9]+/ps_central_admission$'}else{'^/home/root/route_b_sched_slack_[A-Za-z0-9]+/ps_central_admission$'}
    if($build -notmatch $buildPattern -or $bin -notmatch $boardPattern){throw 'Unexpected local deployment'}
    $dir=$bin.Substring(0,$bin.LastIndexOf('/'))
    $hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=5','vitis-vm')
    if(!$seven -and !(Test-Path "$rt/mixed_arm_test.log")){
        ssh @hop "cd $build && scp -p -o BatchMode=yes time_joint_mixed_arm axu3egb:$dir/ && ssh -o BatchMode=yes axu3egb '$dir/time_joint_mixed_arm'" |
            Tee-Object -FilePath "$rt/mixed_arm_test.log"
        if($LASTEXITCODE){throw 'Mixed calendar ARM regression failed'}
    }
    & (Join-Path $PSScriptRoot 'run_capacity_study.ps1') -Output "$out/$proof" -BindAddress 192.168.125.1 -RouteBScheduler
    & $py -m $pkg audit-proof $out @option
    if($LASTEXITCODE){throw 'Control output comparison failed'}
    ssh @hop 'ssh -o BatchMode=yes axu3egb "df -k /; ps | tail -9; netstat -anu"' |
        Set-Content -LiteralPath "$rt/board_after.log"
} finally {
    if((Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        Remove-Item -LiteralPath $lock
    }
}
