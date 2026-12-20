param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
if(!(Test-Path "$root/payload/measure.schedule")){throw "Missing offline inputs"}
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
$attempt=Join-Path $root ("attempt_"+$token.Substring(0,8))
New-Item -ItemType Directory -Path $attempt | Out-Null
$path=(Resolve-Path "$root/payload").Path
$files=Get-ChildItem -Path $path -File -Recurse | Where-Object { $_.Name -ne 'files.sha256' } | Sort-Object FullName
$files | ForEach-Object { (Get-FileHash -LiteralPath $_.FullName).Hash.ToLower()+"  "+$_.FullName.Substring($path.Length+1).Replace('\','/') } | Set-Content -Encoding ascii "$attempt/files.win"
foreach($name in @('measure.sh','files.sha256')){
    $from=if($name -eq 'measure.sh'){"$PSScriptRoot/measure.sh"}else{"$attempt/files.win"}
    $to=if($name -eq 'measure.sh'){"$attempt/measure.sh"}else{"$path/files.sha256"}
    [IO.File]::WriteAllText($to,[IO.File]::ReadAllText($from).Replace("`r`n","`n"),[Text.UTF8Encoding]::new($false))
}
tar -cf "$attempt/inputs.tar" -C $root payload
if($LASTEXITCODE){throw "tar failed"}
$vm=(ssh -o BatchMode=yes -o ConnectTimeout=8 vitis-vm 'mktemp -d /tmp/tier3check_XXXXXXXX').Trim()
if($LASTEXITCODE -or $vm -notmatch '^/tmp/tier3check_[a-zA-Z0-9]+$'){throw "Ubuntu directory unavailable"}
$vm | Set-Content "$attempt/vm.txt"
scp -q -o BatchMode=yes "$attempt/inputs.tar" "$attempt/measure.sh" "vitis-vm:$vm/"
if($LASTEXITCODE){throw "Ubuntu input upload failed"}
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$attempt;purpose='isolated new DNN acceptance'} | ConvertTo-Json | Set-Content "$lock/owner.json"
    if(netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'){throw "AirSim busy"}
    Write-Output "Attempt $attempt $vm"
    ssh -o BatchMode=yes -o ServerAliveInterval=15 vitis-vm "cd $vm && bash measure.sh > build_run.log 2>&1; rc=`$?; tail -n 26 build_run.log; exit `$rc"
    $rc=$LASTEXITCODE
    scp -q -r -o BatchMode=yes "vitis-vm:$vm/build_run.log" "vitis-vm:$vm/result" "$attempt/"
    if($LASTEXITCODE -or $rc){throw "Retained attempt, check build_run.log"}
} finally {
    if((Test-Path "$lock/owner.json") -and (Get-Content "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
