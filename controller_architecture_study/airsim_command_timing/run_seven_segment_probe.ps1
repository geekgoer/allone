param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][string]$VitisDirectory,
      [switch]$PairReplay,[switch]$BoundaryReplay)
$ErrorActionPreference='Stop'
$Output=(Resolve-Path -LiteralPath $Output).Path
$root=Join-Path $Output 'segmentation'
if($BoundaryReplay){
    $PairReplay=$true
    $root=Join-Path $root 'boundary_replay'
}
$lock=Join-Path (Split-Path -Parent $Output) 'route_b_shared_board.lock'
$lease=Get-Content -LiteralPath "$lock/owner.json" -Raw | ConvertFrom-Json
if($lease.output.Replace('\','/') -ne $Output.Replace('\','/') -or
   !(Get-Process -Id $lease.pid -ErrorAction SilentlyContinue)){throw 'No active campaign lease'}
if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim is active'}
if($VitisDirectory -notmatch '^/home/cwc/dpu_work/237D_work/central_45_seven_segment_[0-9_]+_segmentation/arm_([0-9]+|pairs)$'){
    throw 'Unexpected segment build directory'
}
$hop=@('-o','BatchMode=yes','-b','192.168.125.1','-o','ConnectTimeout=6','vitis-vm')
$scp=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
$probe=(ssh @hop 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/route_b_seven_seg_XXXXXX"').Trim()
if($LASTEXITCODE -or $probe -notmatch '^/home/root/route_b_seven_seg_[A-Za-z0-9]+$'){throw 'Fresh segment probe path failed'}
$hostWork=(ssh @hop 'mktemp -d /tmp/route_b_seven_seg_XXXXXX').Trim()
if($LASTEXITCODE -or $hostWork -notmatch '^/tmp/route_b_seven_seg_[A-Za-z0-9]+$'){throw 'Fresh segment host path failed'}
$record=if($PairReplay){'board_pair_path.txt'}else{'board_probe_path.txt'}
$probe | Set-Content -LiteralPath "$root/$record" -Encoding ascii
$local=if($PairReplay){@("$root/pairs.raw","$root/pairs.schedule")}else{
    @(Get-ChildItem -LiteralPath $root -File | Where-Object {
        $_.Name -in 'validation.raw','validation.expected','golden.raw','golden.expected','development.raw'
    } | ForEach-Object FullName)
}
scp @scp $local "vitis-vm:${hostWork}/"
if($LASTEXITCODE){throw 'Probe inputs upload failed'}
$files=if($PairReplay){'pairs.raw pairs.schedule'}else{'*.raw *.expected'}
ssh @hop "cd $VitisDirectory && sha256sum -c SHA256SUMS.txt && scp -o BatchMode=yes segment_probe test_activation_slot axu3egb:$probe/ && cd $hostWork && scp -o BatchMode=yes $files axu3egb:$probe/"
if($LASTEXITCODE){throw 'Probe stage failed'}
if($PairReplay){
    ssh @hop "cd $hostWork && ssh -o BatchMode=yes axu3egb 'cd $probe && ./segment_probe replay pairs.raw pairs.schedule device_pairs.csv' > device_pairs.stdout 2> device_pairs.stderr && scp -o BatchMode=yes axu3egb:$probe/device_pairs.csv ."
    $rc=$LASTEXITCODE
    $fetch=@('stdout','stderr') | ForEach-Object {"vitis-vm:${hostWork}/device_pairs.$_"}
    if(!$rc){$fetch+="vitis-vm:${hostWork}/device_pairs.csv"}
    scp @scp $fetch "$root/"
    if($rc -or $LASTEXITCODE){throw 'Pair replay did not complete'}
    return
}
ssh @hop "ssh -o BatchMode=yes axu3egb '$probe/test_activation_slot'" | Set-Content -LiteralPath "$root/arm_activation_test.txt"
if($LASTEXITCODE){throw 'Activation ownership ARM test failed'}
foreach($s in 'golden','development','validation'){
    $expected=if($s -eq 'development'){'-'}else{"$s.expected"}
    $name="probe_$s"
    ssh @hop "cd $hostWork && ssh -o BatchMode=yes axu3egb 'cd $probe && ./segment_probe $s $s.raw $expected $name' > $name.stdout 2> $name.stderr"
    $rc=$LASTEXITCODE
    ssh @hop "cd $hostWork && scp -o BatchMode=yes axu3egb:$probe/$name.csv ."
    $available=$LASTEXITCODE -eq 0
    $files=@('stdout','stderr') | ForEach-Object {"vitis-vm:${hostWork}/$name.$_"}
    if($available){$files+= "vitis-vm:${hostWork}/$name.csv"}
    scp @scp $files "$root/"
    if($LASTEXITCODE){throw 'Cannot retrieve probe results'}
    "$s $rc" | Add-Content -LiteralPath "$root/probe_exit_codes.txt"
}
& 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe' -m controller_architecture_study.airsim_command_timing.seven_segment.study audit $Output
if($LASTEXITCODE){throw 'Probe audit failed'}
