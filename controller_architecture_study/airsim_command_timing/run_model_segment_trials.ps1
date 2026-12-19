param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][ValidateSet('model-development','model-holdout','segment-development','segment-holdout')][string[]]$Stage)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$lock=Join-Path (Split-Path -Parent $out) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$out;purpose='Three-aircraft model and segment study'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    $python='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
    $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
    foreach($name in $Stage) {
        $target=Join-Path $out $name
        if(!(Test-Path -LiteralPath "$target/gate3_freeze.json")){throw "Missing frozen phase $name"}
        for($i=0;$i -lt 12;$i++){
            $open=netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'
            if(!$open){break}
            Start-Sleep -Milliseconds 500
        }
        if($open){throw 'AirSim ports busy'}
        $memory=& $python -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(int(min(m)<6*2**30))'
        "$(Get-Date -Format o) $name begin (physical, commit GiB) $memory" | Add-Content -LiteralPath "$out/runtime/progress.log"
        if($LASTEXITCODE){throw 'Below 6 GiB physical memory or commit before startup'}
        $ok=$false
        try {
            & "$PSScriptRoot/run_large_pool.ps1" -Output $target -Stage six-gate-risk -StartupSeconds 90 -MemoryFloorGiB 6 -CommitFloorGiB 6
            $ok=$?
        } finally {"$(Get-Date -Format o) $name exit passed=$ok" | Add-Content -LiteralPath "$out/runtime/progress.log"}
        if(!$ok){throw "Flight stage $name interrupted. Registered trials are preserved."}
    }
} finally {
    if((Test-Path -LiteralPath "$lock/owner.json") -and
       (Get-Content -LiteralPath "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
