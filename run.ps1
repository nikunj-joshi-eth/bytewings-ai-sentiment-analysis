param(
    [ValidateSet('dashboard', 'prepare', 'train', 'evaluate', 'pipeline', 'test', 'api')]
    [string]$Task = 'dashboard',
    [int]$Port = 8501
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $ProjectPython = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path $ProjectPython)) { throw 'Run setup.ps1 first.' }
    function Invoke-ProjectPython {
        & $ProjectPython @args
        if ($LASTEXITCODE -ne 0) { throw "Python command failed ($LASTEXITCODE): $args" }
    }
    switch ($Task) {
        'dashboard' { Invoke-ProjectPython -m streamlit run dashboard.py --server.port $Port --server.address 127.0.0.1 }
        'prepare' { Invoke-ProjectPython prepare.py }
        'train' { Invoke-ProjectPython train.py }
        'evaluate' { Invoke-ProjectPython evaluate.py }
        'pipeline' {
            Invoke-ProjectPython prepare.py
            Invoke-ProjectPython train.py
            Invoke-ProjectPython evaluate.py
        }
        'test' { Invoke-ProjectPython -m pytest -q }
        'api' { Invoke-ProjectPython -m uvicorn api:app --host 127.0.0.1 --port $Port }
    }
} finally {
    Pop-Location
}
