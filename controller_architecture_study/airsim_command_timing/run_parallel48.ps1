param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][string[]]$Stages,[string]$TraceProject='')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$root=(Resolve-Path -LiteralPath $Output).Path
$lock=Join-Path (Split-Path -Parent $root) 'route_b_shared_board.lock'
$token=[guid]::NewGuid().ToString()
New-Item -ItemType Directory -Path $lock | Out-Null
try {
    @{token=$token;pid=$PID;output=$root;purpose='48 aircraft and independent three-lane campaign'} |
        ConvertTo-Json | Set-Content -LiteralPath "$lock/owner.json"
    $py='F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
    $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
    foreach($stage in $Stages) {
        if($stage -match '(^[./]|\.\.|[\\:]|/$)' -or $stage -notmatch '^[a-zA-Z0-9/_-]+$'){throw 'Invalid campaign path'}
        $folder=Join-Path $root $stage
        if(!(Test-Path -LiteralPath "$folder/gate3_freeze.json")){throw "Missing freeze $stage"}
        for($i=0;$i -lt 24;$i++){
            $open=netstat -ano -p tcp | Select-String ':(41451|41593)\s+.*LISTENING'
            if(!$open){break}; Start-Sleep -Milliseconds 500
        }
        if($open){throw 'AirSim ports busy'}
        $memory=& $py -c 'from controller_architecture_study.airsim_command_timing.frozen_schedule import windows_memory; m=windows_memory(); print(tuple(round(x/2**30,2) for x in m)); raise SystemExit(int(min(m)<6*2**30))'
        "$(Get-Date -Format o) START $stage memory $memory" | Add-Content -LiteralPath "$root/runtime/progress.log"
        if($LASTEXITCODE){throw 'Below 6 GiB physical or committed memory'}
        $ok=$false
        try {
            $extra=if($TraceProject){@{TraceProject=$TraceProject}}else{@{}}
            & "$PSScriptRoot/run_large_pool.ps1" -Output $folder -Stage six-gate-risk -StartupSeconds 90 -MemoryFloorGiB 6 -CommitFloorGiB 6 @extra
            $ok=$?
        } finally {"$(Get-Date -Format o) END $stage ok=$ok" | Add-Content -LiteralPath "$root/runtime/progress.log"}
        if(!$ok){throw "Registered starts in $stage have been preserved"}
    }
} finally {
    if((Test-Path -LiteralPath "$lock/owner.json") -and
       (Get-Content -LiteralPath "$lock/owner.json" -Raw|ConvertFrom-Json).token -eq $token){
        Remove-Item -LiteralPath "$lock/owner.json"
        [IO.Directory]::Delete($lock)
    }
}
