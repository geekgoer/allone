param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$r=Join-Path (Resolve-Path -LiteralPath $Output).Path 'runtime'
$hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
$vm=(ssh @hop 'mktemp -d /tmp/route_b_tier3_ps_XXXXXX').Trim()
if($LASTEXITCODE -or $vm -notmatch '^/tmp/route_b_tier3_ps_[A-Za-z0-9]+$'){throw 'Vitis build directory unavailable'}
$vm | Set-Content -LiteralPath "$r/build_host.txt"
[IO.File]::WriteAllText("$r/build.sh",[IO.File]::ReadAllText("$PSScriptRoot/pilot_build.sh").Replace("`r`n","`n"))
scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "$r/source.tar" "$r/build.sh" "vitis-vm:$vm/"
if($LASTEXITCODE){throw 'Vitis source upload failed'}
ssh @hop "cd $vm && bash build.sh" *>&1 | Tee-Object -FilePath "$r/build.log"
if($LASTEXITCODE){throw 'Private PS build failed'}
New-Item -ItemType Directory "$r/arm_resources" | Out-Null
scp -q -o BatchMode=yes -o BindAddress=192.168.125.1 "vitis-vm:$vm/build/ps_central_admission" "$r/arm_resources/"
if($LASTEXITCODE){throw 'Private executable retrieval failed'}
