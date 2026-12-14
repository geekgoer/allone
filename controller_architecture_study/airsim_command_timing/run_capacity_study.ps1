param([Parameter(Mandatory=$true)][string]$Output,[string]$BindAddress,[switch]$VitisBridge,[switch]$RouteBScheduler)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$ssh=@('-o','BatchMode=yes')
$scp=@('-o','BatchMode=yes')
if($BindAddress){$ssh+=@('-b',$BindAddress);$scp+=@('-o',"BindAddress=$BindAddress")}
if($VitisBridge) {
    $bridge=@('-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185')
    $ssh+=@('-b','192.168.77.1')+$bridge
    $scp+=@('-o','BindAddress=192.168.77.1')+$bridge
}
$snapshot=ssh @ssh vitis-vm 'ssh -o BatchMode=yes axu3egb "ps; netstat -anu; ls /sys/class/dpu /sys/kernel/debug 2>/dev/null || true"'
if($LASTEXITCODE -ne 0 -or $snapshot -match 'pool237_runner|ps_central_admission|ps_obligation|ps_onboard|tail_recovery|benchmark_segments|capacity_replay') { throw 'Board unavailable or occupied.' }
$snapshot | Set-Content -Encoding ascii "$out/board_idle.log"
$manifest=Get-Content -Raw -LiteralPath "$out/replay_freeze.json"|ConvertFrom-Json
$hostBuild=if($manifest.private_staging){
    $temp=(ssh @ssh vitis-vm 'mktemp -d /tmp/tcs_capacity_replay_XXXXXX').Trim()
    if($LASTEXITCODE){throw 'Private Vitis staging allocation failed.'}
    $temp | Set-Content -Encoding ascii "$out/build_host_used.txt"
    $temp
}else{(Get-Content -Raw -LiteralPath "$out/build_host.txt").Trim()}
if($hostBuild -notmatch '^/tmp/tcs_capacity_replay_[A-Za-z0-9]+$') { throw 'Unexpected Vitis replay build directory.' }
$prefix=if($RouteBScheduler){'route_b_sched_replay'}else{'tcs_capacity_replay'}
$install=(ssh @ssh vitis-vm "ssh -o BatchMode=yes axu3egb 'mktemp -d /home/root/${prefix}_XXXXXX'").Trim()
if($LASTEXITCODE -ne 0 -or $install -notmatch "^/home/root/${prefix}_[A-Za-z0-9]+$") { throw 'Board replay directory allocation failed.' }
$install | Set-Content -Encoding ascii "$out/board_path.txt"
$names=$manifest.scenarios.psobject.Properties.Name
$local=@("$out/raw237.bin") + @($names | ForEach-Object { "$out/$_.json" })
if($manifest.private_staging){$local+=@("$out/SHA256SUMS.txt","$out/capacity_replay")}
$exe=Get-FileHash -LiteralPath "$out/capacity_replay"
$expected=$exe.Hash.ToLowerInvariant()
& scp @scp @local "vitis-vm:$hostBuild/"
if($LASTEXITCODE -ne 0) { throw 'Vitis input upload failed.' }
$files=@('capacity_replay','SHA256SUMS.txt','raw237.bin') + @($names | ForEach-Object { "$_.json" })
if($names -match '[^a-z0-9_]') { throw 'Unexpected scenario name.' }
$reusable=$manifest.reuse_board_binary
if($reusable){
    if($reusable -notmatch '^/home/root/tcs_capacity_replay_[A-Za-z0-9]+$'){throw 'Unexpected replay reuse directory.'}
    $files=$files|Where-Object {$_ -ne 'capacity_replay'}
    ssh @ssh vitis-vm "ssh -o BatchMode=yes axu3egb 'ln $reusable/capacity_replay $install/capacity_replay'"
    if($LASTEXITCODE){throw 'Board replay binary could not be linked.'}
}
ssh @ssh vitis-vm "cd $hostBuild && sha256sum -c SHA256SUMS.txt && scp -p -o BatchMode=yes $($files -join ' ') axu3egb:$install/"
if($LASTEXITCODE -ne 0) { throw 'Board deployment failed.' }
$actual=ssh @ssh vitis-vm "ssh -o BatchMode=yes axu3egb 'sha256sum $install/capacity_replay'"
if($LASTEXITCODE -ne 0 -or $actual -cnotlike "$expected *") { throw 'Board binary hash mismatch.' }
$actual | Set-Content -Encoding ascii "$out/board_binary_verify.txt"
if(-not $reusable){
    ssh @ssh vitis-vm "ssh -o BatchMode=yes axu3egb 'chmod u+x $install/capacity_replay'"
    if($LASTEXITCODE){throw 'Board replay binary could not be marked executable.'}
}
foreach($name in $names) {
    if (Test-Path -LiteralPath "$out/$name.jsonl") {
        $done = Test-Path -LiteralPath "$out/exit_codes.txt"
        if($done -and (Get-Content -LiteralPath "$out/exit_codes.txt") -ccontains "$name 0" -and
           (Test-Path -LiteralPath "$out/$name.stderr")) { continue }
        throw "Preserved incomplete first attempt already exists for $name"
    }
    Write-Output "REPLAY $name"
    $recordFlag=if($name -match '_buffered\d+$'){' --buffered'}else{''}
    ssh @ssh vitis-vm "ssh -o BatchMode=yes axu3egb 'cd $install && ./capacity_replay raw237.bin $name.json$recordFlag > $name.jsonl 2> $name.stderr'"
    $code=$LASTEXITCODE
    ssh @ssh vitis-vm "cd $hostBuild && scp -o BatchMode=yes axu3egb:$install/$name.jsonl axu3egb:$install/$name.stderr ."
    if($LASTEXITCODE -eq 0) {
        scp @scp "vitis-vm:$hostBuild/$name.jsonl" "vitis-vm:$hostBuild/$name.stderr" "$out/"
        if($LASTEXITCODE -ne 0) { throw "Cannot retrieve $name" }
    } else { throw "Cannot retrieve $name from board" }
    "$name $code" | Add-Content -Encoding ascii "$out/exit_codes.txt"
    if($code -ne 0){throw "Replay failed for $name, see its captured output"}
}
