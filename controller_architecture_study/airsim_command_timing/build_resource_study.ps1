param(
    [Parameter(Mandatory=$true)][string]$Output,
    [switch]$Pipeline,
    [switch]$VitisBridge,
    [ValidatePattern('^/tmp/tcs_[a-zA-Z0-9_]+/ps_runtime$')][string]$PsRuntime
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$o=(Resolve-Path -LiteralPath $Output).Path
$net=@('-o','BindAddress=192.168.125.1')
if($VitisBridge) {
    $net=@('-o','BindAddress=192.168.77.1','-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185')
}
$w=ssh -o BatchMode=yes @net vitis-vm 'mktemp -d /tmp/tcs_joint18_resources_XXXXXX'
if ($LASTEXITCODE -ne 0 -or $w -notmatch '^/tmp/tcs_joint18_resources_[A-Za-z0-9]+$') { throw 'Build directory allocation failed' }
$w | Set-Content -Encoding ascii -LiteralPath "$o/build_host_path.txt"
$names=@('ps_central_admission.cpp','joint_live.hpp','joint_calendar.hpp','deferred_recheck.hpp',
         'build_ps_central_admission.sh','joint_calendar_test.cpp')
if ($Pipeline) { $names+= @('resource_pipeline.hpp','joint_policy.hpp','fleet24_calendar.hpp','gate_risk_policy.hpp') }
$files=$names | ForEach-Object { Join-Path $PSScriptRoot $_ }
& scp -o BatchMode=yes @net @files ("vitis-vm:"+$w+"/")
if ($LASTEXITCODE -ne 0) { throw 'Source upload failed' }
$prev='controller_architecture_study/results/central_switchback_duel_20261207_001/build_transfer.txt'
$cmd=(Get-Content $prev -Raw).Trim().Replace('/tmp/tcs_joint18_switchback_1yx3r6',$w).Replace('build_transfer','build_resources')
if($PsRuntime){$cmd=$cmd.Replace('/tmp/tcs_whole_bend_build_ulqC00/ps_runtime',$PsRuntime)}
if ($Pipeline) { $cmd=$cmd.Replace('&& bash', '&& FALCON_RESOURCE_PIPELINE=1 bash') }
$cmd | Set-Content -Encoding ascii -LiteralPath "$o/build_command.txt"
$ErrorActionPreference='Continue'
ssh -o BatchMode=yes @net vitis-vm "$cmd && g++ -std=c++14 -O2 joint_calendar_test.cpp -o calendar_test && ./calendar_test" 2>&1 |
    Tee-Object -FilePath "$o/build_console.log"
$status=$LASTEXITCODE
$ErrorActionPreference='Stop'
if ($status -ne 0) { throw 'ARM compilation or host regression failed' }
New-Item -ItemType Directory "$o/arm_resources" | Out-Null
scp -o BatchMode=yes @net "vitis-vm:$w/build_resources/ps_central_admission" "vitis-vm:$w/build_resources/SHA256SUMS.txt" "$o/arm_resources/"
if ($LASTEXITCODE -ne 0) { throw 'ARM download failed' }
