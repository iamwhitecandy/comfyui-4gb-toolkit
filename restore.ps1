<#
.SYNOPSIS
  Разворачивает набор custom nodes, безопасных pip-зависимостей, локального ComfyUI_LocalVLM
  (с llama.cpp Vulkan), конфигов, воркфлоу и открытых моделей в ComfyUI Windows Portable (4 GB VRAM).

.EXAMPLE
  .\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable"

.EXAMPLE
  .\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable" -WithExtended -ModelQuant Q2_K
#>

[CmdletBinding()]
param(
    [string]$ComfyRoot = "C:\ComfyUI_windows_portable",
    [string]$HfToken = $env:HF_TOKEN,
    [ValidateSet("Q4_0", "Q2_K")]
    [string]$ModelQuant = "Q4_0",
    [switch]$WithExtended,
    [switch]$PinCommits,
    [switch]$SkipDownloads
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ComfyDir = Join-Path $ComfyRoot "ComfyUI"
$PyExe = Join-Path $ComfyRoot "python_embeded\python.exe"

if (-not (Test-Path $ComfyDir)) {
    throw "ComfyUI directory not found at '$ComfyDir'. Install ComfyUI Windows Portable first (v0.46.0+ with native Krea 2 support) and pass -ComfyRoot."
}
if (-not (Test-Path $PyExe)) {
    throw "Embedded Python not found at '$PyExe'."
}

Write-Host "ComfyUI 4GB VRAM Restore -> $ComfyRoot (Quant: $ModelQuant)" -ForegroundColor Cyan

$nodesSpec = Get-Content (Join-Path $RepoDir "custom-nodes.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$modelsSpec = Get-Content (Join-Path $RepoDir "models-manifest.json") -Raw -Encoding UTF8 | ConvertFrom-Json

Write-Host "`n[1/5] Installing custom nodes..." -ForegroundColor Yellow
$cnDir = Join-Path $ComfyDir "custom_nodes"
$nodeList = @($nodesSpec.core)
if ($WithExtended) {
    $nodeList += @($nodesSpec.extended)
}

foreach ($node in $nodeList) {
    $dest = Join-Path $cnDir $node.name
    if (Test-Path $dest) {
        Write-Host "  Exists: $($node.name)"
    } else {
        Write-Host "  Cloning $($node.name)..."
        if ($PinCommits) {
            & git clone $node.repo $dest
            & git -C $dest checkout $node.commit
        } else {
            & git clone --depth 1 $node.repo $dest
        }
    }
}

foreach ($loc in @($nodesSpec.local_core_nodes)) {
    $src = Join-Path $RepoDir $loc.source_dir
    $dst = Join-Path $cnDir $loc.name
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item -Path "$src\*" -Destination $dst -Recurse -Force
    Write-Host "  Copied local core node: $($loc.name)"
}

if ($WithExtended) {
    foreach ($loc in @($nodesSpec.local_extended_nodes)) {
        $src = Join-Path $RepoDir $loc.source_dir
        $dst = Join-Path $cnDir $loc.name
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        Copy-Item -Path "$src\*" -Destination $dst -Recurse -Force
        Write-Host "  Copied local extended node: $($loc.name)"
    }
}

# Install only missing packages via --no-deps to avoid downgrading PyTorch/Transformers on Python 3.13
Write-Host "`n[2/5] Checking Python dependencies..." -ForegroundColor Yellow
$checkScript = @'
import importlib.util
mods = {
    'gguf': 'gguf',
    'piexif': 'piexif',
    'dill': 'dill',
    'simpleeval': 'simpleeval',
    'segment_anything': 'segment-anything',
    'ultralytics': 'ultralytics',
    'thop': 'ultralytics-thop',
    'skimage': 'scikit-image',
    'imageio': 'imageio',
    'lazy_loader': 'lazy-loader',
    'tifffile': 'tifffile',
    'scipy': 'scipy',
    'matplotlib': 'matplotlib',
    'contourpy': 'contourpy',
    'cycler': 'cycler',
    'fontTools': 'fonttools',
    'kiwisolver': 'kiwisolver',
    'pyparsing': 'pyparsing',
    'dateutil': 'python-dateutil',
    'six': 'six',
    'cv2': 'opencv-python-headless',
}
missing = [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]
print("\n".join(missing))
'@
$missingPkgs = @($checkScript | & $PyExe -s -) | Where-Object { $_.Trim() -ne "" }

if ($missingPkgs.Count -eq 0) {
    Write-Host "  All required Python packages are already installed." -ForegroundColor Green
} else {
    Write-Host "  Missing packages: $($missingPkgs -join ', ')"
    foreach ($pkg in $missingPkgs) {
        Write-Host "  pip install --no-deps $pkg"
        & $PyExe -s -m pip install --no-deps $pkg
    }
}

Write-Host "`n[3/5] Restoring configs & workflows..." -ForegroundColor Yellow
Copy-Item (Join-Path $RepoDir "configs\run_nvidia_gpu_4gb.bat") (Join-Path $ComfyRoot "run_nvidia_gpu_4gb.bat") -Force

$wlDir = Join-Path $ComfyDir "user\default\ComfyUI-Impact-Subpack"
New-Item -ItemType Directory -Force -Path $wlDir | Out-Null
Copy-Item (Join-Path $RepoDir "configs\ComfyUI-Impact-Subpack\model-whitelist.txt") (Join-Path $wlDir "model-whitelist.txt") -Force

$loraDsInput = Join-Path $ComfyDir "input\lora_dataset"
$loraDsOut = Join-Path $ComfyDir "output\lora_datasets"
New-Item -ItemType Directory -Force -Path $loraDsInput | Out-Null
New-Item -ItemType Directory -Force -Path $loraDsOut | Out-Null

$aitCfg = Join-Path $RepoDir "configs\krea2_raw_lora_aitoolkit.yaml"
if (Test-Path $aitCfg) {
    Copy-Item $aitCfg (Join-Path $loraDsOut "krea2_raw_lora_aitoolkit.yaml") -Force
}

$wfCoreDst = Join-Path $ComfyDir "user\default\workflows\Krea2_4GB"
New-Item -ItemType Directory -Force -Path $wfCoreDst | Out-Null
Copy-Item (Join-Path $RepoDir "workflows\Krea2_4GB\*.json") $wfCoreDst -Force
Write-Host "  Restored Krea2_4GB workflows -> $wfCoreDst"

if ($WithExtended) {
    $wfExtDst = Join-Path $ComfyDir "user\default\workflows\SDXL_and_Video_4GB"
    New-Item -ItemType Directory -Force -Path $wfExtDst | Out-Null
    Copy-Item (Join-Path $RepoDir "workflows\SDXL_and_Video_4GB\*.json") $wfExtDst -Force
    Write-Host "  Restored SDXL_and_Video_4GB workflows -> $wfExtDst"
}

if ($ModelQuant -eq "Q2_K") {
    Write-Host "  Switching Krea2_4GB workflows to krea-2-Q2_K.gguf..."
    Get-ChildItem $wfCoreDst -Filter "*.json" | ForEach-Object {
        $raw = Get-Content $_.FullName -Raw -Encoding UTF8
        $raw = $raw.Replace("krea-2-Q4_0.gguf", "krea-2-Q2_K.gguf")
        [System.IO.File]::WriteAllText($_.FullName, $raw, (New-Object System.Text.UTF8Encoding($false)))
    }
}

if ($SkipDownloads) {
    Write-Host "`n[4/5] Skipping downloads (-SkipDownloads set)." -ForegroundColor Cyan
} else {
    Write-Host "`n[4/5] Downloading binaries & models..." -ForegroundColor Yellow

    $vkDir = Join-Path $cnDir "ComfyUI_LocalVLM\bin\llama-vulkan"
    $llamaExe = Join-Path $vkDir "llama-server.exe"
    if (-not (Test-Path $llamaExe)) {
        Write-Host "  Fetching latest llama.cpp Windows Vulkan x64 release..."
        New-Item -ItemType Directory -Force -Path $vkDir | Out-Null
        $rels = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8" -Headers @{"User-Agent"="comfyui-restore"}
        $vkAsset = $null
        foreach ($r in $rels) {
            $vkAsset = $r.assets | Where-Object { $_.name -match "win-vulkan-x64\.zip$" } | Select-Object -First 1
            if ($vkAsset) { break }
        }
        if ($vkAsset) {
            $zipTmp = Join-Path $vkDir "llama-vulkan.zip"
            & curl.exe -fL --retry 5 --retry-delay 5 -o $zipTmp $vkAsset.browser_download_url
            if ($LASTEXITCODE -eq 0) {
                & tar.exe -xf $zipTmp -C $vkDir
                Remove-Item -Force $zipTmp -ErrorAction SilentlyContinue
                if (-not (Test-Path $llamaExe)) {
                    $found = Get-ChildItem $vkDir -Recurse -Filter "llama-server.exe" | Select-Object -First 1
                    if ($found) { Move-Item -Path (Join-Path $found.DirectoryName "*") -Destination $vkDir -Force }
                }
                Write-Host "  Installed llama.cpp Vulkan ($($vkAsset.name))" -ForegroundColor Green
            }
        } else {
            Write-Warning "Could not locate llama.cpp win-vulkan-x64.zip release automatically."
        }
    } else {
        Write-Host "  Exists: llama.cpp Vulkan ($llamaExe)"
    }

    $allModels = @($modelsSpec.core_models) + @($modelsSpec.vlm_models)
    foreach ($m in $allModels) {
        if ($m.PSObject.Properties.Name -contains "quant") {
            if ($m.quant -ne $ModelQuant) { continue }
        }

        $destPath = Join-Path $ComfyDir ($m.relative_path -replace '/', '\')
        $destDir = Split-Path -Parent $destPath
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null

        if (($m.PSObject.Properties.Name -contains "manual_placeholder" -and $m.manual_placeholder) -or $m.url -match "YOUR_") {
            if (-not (Test-Path $destPath)) {
                Write-Warning "Manual model required: place $($m.relative_path) or update its URL in models-manifest.json."
            }
            continue
        }

        if (Test-Path $destPath) {
            Write-Host "  Exists: $($m.relative_path)"
            continue
        }

        Write-Host "  Downloading $($m.id) (~$($m.size_mb) MB) -> $($m.relative_path)"
        $curlArgs = @("-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", $destPath)
        if (-not [string]::IsNullOrWhiteSpace($HfToken) -and $m.url -match "huggingface\.co") {
            $curlArgs += @("-H", "Authorization: Bearer $HfToken")
        }
        $curlArgs += $m.url
        & curl.exe @curlArgs
    }
    $HfToken = $null
}

Write-Host "`n[5/5] Restore complete." -ForegroundColor Green
Write-Host "Launch ComfyUI: $(Join-Path $ComfyRoot 'run_nvidia_gpu_4gb.bat')"
Write-Host "Open browser:   http://127.0.0.1:8188 -> Workflows -> Krea2_4GB"
