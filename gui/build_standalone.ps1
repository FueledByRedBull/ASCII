param(
    [string]$EngineDir = "",
    [string]$OutputPath = ""
)

$ErrorActionPreference = "Stop"

$guiDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoDir = Split-Path -Parent $guiDir

if ([string]::IsNullOrWhiteSpace($EngineDir)) {
    $candidates = @(
        (Join-Path $repoDir "build-noopencv"),
        (Join-Path $repoDir "dist")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $candidate "ascii-engine.exe") -PathType Leaf) {
            $EngineDir = $candidate
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($EngineDir) -or -not (Test-Path -LiteralPath (Join-Path $EngineDir "ascii-engine.exe") -PathType Leaf)) {
    throw "Could not find ascii-engine.exe. Pass -EngineDir pointing to a built engine directory (e.g. build-noopencv)."
}

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $OutputPath = Join-Path $repoDir "dist\ascii-studio.exe"
}

$requiredFiles = @(
    "ascii-engine.exe",
    "SDL2.dll",
    "avcodec-62.dll",
    "avformat-62.dll",
    "avutil-60.dll",
    "swresample-6.dll",
    "swscale-9.dll",
    "zstd.dll"
)

$stageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ascii-studio-stage-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

try {
    foreach ($name in $requiredFiles) {
        $src = Join-Path $EngineDir $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required runtime file: $src"
        }
        Copy-Item -LiteralPath $src -Destination $stageDir -Force
    }

    # Include MSVC CRT and OpenMP redistributable DLLs when Visual Studio redistributables are installed.
    $redistRoots = @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Professional\VC\Redist\MSVC",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Enterprise\VC\Redist\MSVC"
    )
    $redistNames = @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")
    foreach ($root in $redistRoots) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) {
            continue
        }
        $latest = Get-ChildItem -LiteralPath $root -Directory | Where-Object { $_.Name -match '^\d+\.' } | Sort-Object Name -Descending | Select-Object -First 1
        if (-not $latest) {
            continue
        }
        $foundAll = $true
        foreach ($dll in $redistNames) {
            $match = Get-ChildItem -LiteralPath (Join-Path $latest.FullName "x64") -Recurse -Filter $dll -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -notmatch 'onecore|spectre|debug' } |
                Select-Object -First 1
            if ($match) {
                Copy-Item -LiteralPath $match.FullName -Destination $stageDir -Force
            } else {
                $foundAll = $false
            }
        }
        if ($foundAll) {
            break
        }
    }

    Push-Location $guiDir
    try {
        if (-not (Test-Path -LiteralPath (Join-Path $guiDir "node_modules") -PathType Container)) {
            Write-Host "[1/3] Installing GUI frontend dependencies..."
            npm ci --no-audit --no-fund
            if ($LASTEXITCODE -ne 0) {
                throw "npm ci failed with exit code $LASTEXITCODE"
            }
        }

        Write-Host "[2/3] Building frontend bundle (gui/dist)..."
        npm run build
        if ($LASTEXITCODE -ne 0) {
            throw "npm run build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    Write-Host "[3/3] Building single-file standalone ascii-studio.exe..."
    $prevBundle = $env:ASCII_BUNDLE_ENGINE_DIR
    $env:ASCII_BUNDLE_ENGINE_DIR = $stageDir
    try {
        Push-Location (Join-Path $guiDir "src-tauri")
        try {
            cargo build --release --features "custom-protocol embedded-engine"
            if ($LASTEXITCODE -ne 0) {
                throw "cargo build failed with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    } finally {
        if ($null -eq $prevBundle) {
            Remove-Item Env:ASCII_BUNDLE_ENGINE_DIR -ErrorAction SilentlyContinue
        } else {
            $env:ASCII_BUNDLE_ENGINE_DIR = $prevBundle
        }
    }

    $builtExe = Join-Path $guiDir "src-tauri\target\release\ascii-studio.exe"
    if (-not (Test-Path -LiteralPath $builtExe -PathType Leaf)) {
        throw "Expected built executable was not found: $builtExe"
    }

    $outParent = Split-Path -Parent $OutputPath
    if (-not [string]::IsNullOrWhiteSpace($outParent)) {
        New-Item -ItemType Directory -Path $outParent -Force | Out-Null
    }
    Copy-Item -LiteralPath $builtExe -Destination $OutputPath -Force
    $sizeMb = [math]::Round((Get-Item -LiteralPath $OutputPath).Length / 1MB, 2)
    Write-Host "[OK] Standalone executable written to $OutputPath ($sizeMb MB)"
} finally {
    Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
}
