Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $repoRoot ".venv"
$portablePythonRoot = Join-Path $repoRoot ".python-portable"
$portablePythonZip = Join-Path $portablePythonRoot "python-3.10.11-embed-amd64.zip"
$portablePythonHome = Join-Path $portablePythonRoot "python-3.10.11"
$requirementsPath = Join-Path $repoRoot "requirements.txt"
$pythonVersionRequired = [Version]"3.10.0"
$pythonVersionMax = [Version]"3.11.0"
$portablePythonVersion = "3.10.11"
$portablePythonUrl = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip"
$getPipUrl = "https://bootstrap.pypa.io/get-pip.py"
$torchVersion = "2.11.0+cu130"
$torchIndexUrl = "https://download.pytorch.org/whl/cu130"

function Write-Step {
    param([string]$Message)
    Write-Host "[setup] $Message" -ForegroundColor Cyan
}

function Fail-Setup {
    param([string]$Message)
    Write-Host "[setup] $Message" -ForegroundColor Red
    exit 1
}

function Resolve-PythonCommand {
    $candidates = @(
        @{
            Command = "py"
            ProbeArguments = @("-3.10", "-c", "import sys; print(sys.executable)")
            VersionArguments = @("-3.10", "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
            CreateVenvArguments = @("-3.10", "-m", "venv")
        },
        @{
            Command = "python"
            ProbeArguments = @("-c", "import sys; print(sys.executable)")
            VersionArguments = @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
            CreateVenvArguments = @("-m", "venv")
        }
    )

    foreach ($candidate in $candidates) {
        $commandInfo = Get-Command $candidate.Command -ErrorAction SilentlyContinue
        if (-not $commandInfo) {
            continue
        }

        try {
            $pythonExecutable = & $candidate.Command @($candidate.ProbeArguments) 2>$null
            if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($pythonExecutable)) {
                continue
            }

            $versionText = & $candidate.Command @($candidate.VersionArguments)
            $version = [Version]$versionText.Trim()

            if ($version -ge $pythonVersionRequired -and $version -lt $pythonVersionMax) {
                return @{
                    Launcher = $candidate.Command
                    Executable = $pythonExecutable.Trim()
                    Version = $version
                    CreateVenvArguments = $candidate.CreateVenvArguments
                }
            }
        }
        catch {
            continue
        }
    }

    return $null
}

function Ensure-Directory {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Get-PortablePythonExecutable {
    $portablePython = Join-Path $portablePythonHome "python.exe"
    if (Test-Path $portablePython) {
        return $portablePython
    }

    return $null
}

function Initialize-PortablePython {
    Ensure-Directory $portablePythonRoot

    $portablePython = Get-PortablePythonExecutable
    if (-not $portablePython) {
        Write-Step "Python 3.10 was not found on this machine. Downloading a project-local portable Python $portablePythonVersion runtime"
        Write-Host "[setup] Download source: $portablePythonUrl" -ForegroundColor Yellow

        Invoke-WebRequest -UseBasicParsing -Uri $portablePythonUrl -OutFile $portablePythonZip
        if (-not (Test-Path $portablePythonHome)) {
            Ensure-Directory $portablePythonHome
        }

        Expand-Archive -Path $portablePythonZip -DestinationPath $portablePythonHome -Force
        $portablePython = Get-PortablePythonExecutable
        if (-not $portablePython) {
            Fail-Setup "Portable Python was downloaded, but python.exe was not found after extraction."
        }
    }
    else {
        Write-Step "Reusing previously downloaded portable Python at $portablePython"
    }

    $pthPath = Join-Path $portablePythonHome "python310._pth"
    if (Test-Path $pthPath) {
        $pthContent = Get-Content $pthPath
        if ($pthContent -contains "#import site") {
            $updatedContent = $pthContent | ForEach-Object {
                if ($_ -eq "#import site") { "import site" } else { $_ }
            }
            Set-Content -Path $pthPath -Value $updatedContent -Encoding ASCII
        }
    }

    return $portablePython
}

function New-ProjectVenv {
    param(
        [string]$PythonCommand,
        [string[]]$CreateVenvArguments
    )

    $venvCreated = $false
    try {
        $arguments = @($CreateVenvArguments + $venvPath)
        & $PythonCommand @arguments
        if ($LASTEXITCODE -eq 0) {
            $venvCreated = $true
        }
    }
    catch {
        $venvCreated = $false
    }

    if ($venvCreated -and (Test-Path (Join-Path $venvPath "Scripts\python.exe"))) {
        return
    }

    Write-Step "Standard venv creation was not available. Bootstrapping a project-local environment from the portable Python runtime"
    if (Test-Path $venvPath) {
        Remove-Item $venvPath -Recurse -Force
    }

    Ensure-Directory $venvPath
    Copy-Item -Path (Join-Path $portablePythonHome "*") -Destination $venvPath -Recurse

    $venvPython = Join-Path $venvPath "python.exe"
    if (-not (Test-Path $venvPython)) {
        Fail-Setup "Portable environment bootstrap failed because python.exe was not copied into .venv."
    }

    $getPipPath = Join-Path $portablePythonRoot "get-pip.py"
    if (-not (Test-Path $getPipPath)) {
        Write-Step "Downloading get-pip.py for the project-local Python environment"
        Invoke-WebRequest -UseBasicParsing -Uri $getPipUrl -OutFile $getPipPath
    }

    Invoke-Checked -FilePath $venvPython -Arguments @($getPipPath) -FailureMessage "Failed to install pip into the project-local Python environment."
}

function Assert-NvidiaGpuReady {
    $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if (-not $nvidiaSmi) {
        Fail-Setup "NVIDIA GPU environment was not detected. Install a supported NVIDIA driver and make sure nvidia-smi is available before rerunning setup."
    }

    $gpuLines = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $gpuLines) {
        Fail-Setup "nvidia-smi is installed but the GPU information could not be queried. Check the GPU driver state and rerun setup."
    }

    Write-Step "Detected GPU(s):"
    foreach ($gpuLine in $gpuLines) {
        Write-Host "  $gpuLine"
    }
}

function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$FailureMessage
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        Fail-Setup $FailureMessage
    }
}

Write-Step "Checking Python 3.10 availability"
$python = Resolve-PythonCommand
$systemPythonAvailable = $null -ne $python

if ($systemPythonAvailable) {
    Write-Step "Using system Python $($python.Version) at $($python.Executable)"
}
else {
    $portablePython = Initialize-PortablePython
    Write-Step "Using project-local portable Python at $portablePython"
    $python = @{
        Launcher = $portablePython
        Executable = $portablePython
        Version = [Version]$portablePythonVersion
        CreateVenvArguments = @("-m", "venv")
    }
}

Write-Step "Checking NVIDIA GPU and driver"
Assert-NvidiaGpuReady

if (-not (Test-Path $requirementsPath)) {
    Fail-Setup "requirements.txt was not found next to setup.ps1."
}

if (-not (Test-Path $venvPath)) {
    Write-Step "Creating .venv"
    New-ProjectVenv -PythonCommand $python.Launcher -CreateVenvArguments $python.CreateVenvArguments
}
else {
    Write-Step ".venv already exists, reusing it"
}

$venvPython = Join-Path $venvPath "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $venvPython = Join-Path $venvPath "python.exe"
}
if (-not (Test-Path $venvPython)) {
    Fail-Setup "The virtual environment was created, but python.exe was not found inside .venv."
}

Write-Step "Upgrading pip tooling inside .venv"
Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel") -FailureMessage "Failed to upgrade pip tooling."

Write-Step "Installing PyTorch $torchVersion with CUDA 13.0 support"
Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "torch==$torchVersion", "--index-url", $torchIndexUrl) -FailureMessage "Failed to install the pinned CUDA-enabled PyTorch build."

Write-Step "Installing project requirements"
Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "-r", $requirementsPath) -FailureMessage "Failed to install project dependencies from requirements.txt."

Write-Step "Verifying CUDA, torch, Pillow, and core dependencies"
$validationScript = @'
import sys
import diffusers
import huggingface_hub
import PIL
import safetensors
import tokenizers
import torch
import transformers

print(f"Python: {sys.version.split()[0]}")
print(f"Torch: {torch.__version__}")
print(f"Torch CUDA: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Pillow: {PIL.__version__}")
print(f"Diffusers: {diffusers.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"Hugging Face Hub: {huggingface_hub.__version__}")
print(f"Tokenizers: {tokenizers.__version__}")
print(f"Safetensors: {safetensors.__version__}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch in this environment.")
'@
Invoke-Checked -FilePath $venvPython -Arguments @("-c", $validationScript) -FailureMessage "The environment was created, but CUDA or one of the required Python packages is still unavailable."

Write-Step "Setup completed successfully"
Write-Host "Activate the environment with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host "Then run: .\.venv\Scripts\python.exe .\main.py" -ForegroundColor Green