param([Parameter(Mandatory=$true)][string]$Output,
      [ValidateSet('historical','new_development','all_models','delayed_models')]
      [string[]]$BatchName=@('historical','new_development','all_models','delayed_models'))
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='same-input model and segment device comparisons'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    if(netstat -ano -p tcp|Select-String ':(41451|41593)\s+.*LISTENING'){throw 'AirSim ports active'}
    $hop=@('-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5','vitis-vm')
    $scp=@('-o','BatchMode=yes','-o','BindAddress=192.168.125.1')
    $status=ssh @hop 'ssh -o BatchMode=yes axu3egb "ps; df -h /"'
    if($LASTEXITCODE -or $status -match 'ps_central_admission|pool237_runner|tail_recovery|ps_obligation|capacity_replay|segment_probe'){
        throw 'Board unavailable or busy'
    }
    $binary=(Get-Content -Raw -LiteralPath "$root/runtime/board_binary.txt").Trim()
    $compiled=(Get-Content -Raw -LiteralPath "$root/runtime/replay_host.txt").Trim()
    if($binary -notmatch '^/home/root/route_b_sched_model_segment_[A-Za-z0-9]+/ps_central_admission$' -or
       $compiled -notmatch '^/tmp/route_b_model_segment_replay_[A-Za-z0-9]+$'){throw 'Unexpected campaign deployment'}
    $private=$binary.Substring(0,$binary.LastIndexOf('/'))
    $old='/home/root/route_b_sched_seven_VxkTaM/capacity_replay'
    ssh @hop "ssh -o BatchMode=yes axu3egb 'mkdir -p $private/replay' && cd $compiled/build && sha256sum -c SHA256SUMS.txt && (ssh -o BatchMode=yes axu3egb 'test -f $private/replay/segment_probe && test -f $private/replay/test_activation_slot' || scp -o BatchMode=yes segment_probe test_activation_slot axu3egb:$private/replay/)"
    if($LASTEXITCODE){throw 'Replay binary transfer failed'}
    ssh @hop "ssh -o BatchMode=yes axu3egb 'cd $private/replay && (test -f capacity_replay || cp $old .) && sha256sum segment_probe capacity_replay && ./test_activation_slot'" |
        Set-Content -LiteralPath "$root/runtime/replay_deployment_$token.log"
    if($LASTEXITCODE){throw 'Activation test failed'}
    foreach($batch in $BatchName) {
        $dest="$root/device/$batch"
        if(!(Test-Path -LiteralPath "$dest/provenance.json")){continue}
        $modelBatch=$batch.EndsWith('_models')
        $result=if($modelBatch){'device.jsonl'}else{'device.csv'}
        if(Test-Path -LiteralPath "$dest/$result"){continue}
        if((Test-Path -LiteralPath "$dest/device.stdout") -or (Test-Path -LiteralPath "$dest/device.stderr")){
            throw "Prior attempt for $batch is present and will be kept"
        }
        $files=if($modelBatch){@('vectors.bin','schedule.json')}else{@('pairs.raw','pairs.schedule')}
        $runName="${batch}_$($token.Substring(0,8))"
        $remote="$private/replay/$runName"
        $cmd=if($modelBatch){'../capacity_replay vectors.bin schedule.json --buffered > device.jsonl'}else{
            '../segment_probe replay pairs.raw pairs.schedule device.csv'
        }
        ssh @hop "mkdir $compiled/$runName && ssh -o BatchMode=yes axu3egb 'mkdir $remote'"
        if($LASTEXITCODE){throw "Replay output path occupied for $batch"}
        scp @scp ($files|ForEach-Object{"$dest/$_"}) "vitis-vm:$compiled/$runName/"
        if($LASTEXITCODE){throw "Replay inputs could not be uploaded for $batch"}
        $inputs=$files -join ' '
        ssh @hop "cd $compiled/$runName && scp -o BatchMode=yes $inputs axu3egb:$remote/ && ssh -o BatchMode=yes axu3egb 'cd $remote && $cmd' > device.stdout 2> device.stderr && scp -o BatchMode=yes axu3egb:$remote/$result ."
        $code=$LASTEXITCODE
        scp @scp "vitis-vm:$compiled/$runName/device.stdout" "vitis-vm:$compiled/$runName/device.stderr" "$dest/"
        if($code -or $LASTEXITCODE){throw "Device first attempt failed for $batch"}
        scp @scp "vitis-vm:$compiled/$runName/$result" "$dest/"
        if($LASTEXITCODE){throw "Cannot recover device result for $batch"}
    }
} finally {
    if((Test-Path -LiteralPath "$lock/owner.json") -and
       (Get-Content -LiteralPath "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
