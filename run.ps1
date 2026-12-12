<#
.SYNOPSIS
    Flipkart Review API - Windows PowerShell Launcher
.DESCRIPTION
    Automatically sets up a virtual environment and runs the API or crawler on Windows.
#>

function Test-WorkingPython {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$PrefixArgs = @()
    )
    $ErrorActionPreference = "Continue"
    try {
        $cmdInfo = Get-Command $Exe -ErrorAction SilentlyContinue
        if (-not $cmdInfo -and -not (Test-Path -LiteralPath $Exe)) {
            return $false
        }
        & $Exe @PrefixArgs -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

Push-Location -LiteralPath $PSScriptRoot -ErrorAction Stop
$exitCode = 1
try {
    $venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $pythonCmd = $null
    $pythonArgs = @()

    if ((Test-Path -LiteralPath $venvPython) -and (Test-WorkingPython -Exe $venvPython)) {
        $pythonCmd = $venvPython
        $pythonArgs = @("run.py") + $args
    } elseif (Test-WorkingPython -Exe "py" -PrefixArgs @("-3")) {
        $pythonCmd = "py"
        $pythonArgs = @("-3", "run.py") + $args
    } elseif (Test-WorkingPython -Exe "python") {
        $pythonCmd = "python"
        $pythonArgs = @("run.py") + $args
    } elseif (Test-WorkingPython -Exe "python3") {
        $pythonCmd = "python3"
        $pythonArgs = @("run.py") + $args
    } else {
        Write-Host "[-] Error: Python 3.9+ is not installed or not in PATH." -ForegroundColor Red
        Write-Host "    Please install Python 3.9+ from https://www.python.org/" -ForegroundColor Yellow
        exit 1
    }

    $ErrorActionPreference = "Continue"
    & $pythonCmd @pythonArgs
    $exitCode = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }
} finally {
    Pop-Location
}

exit $exitCode
