<#
.SYNOPSIS
    Builds mimalloc (pinned release) as a static library for the fast-sddp extension on Windows.

.DESCRIPTION
    Downloads the release tarball from GitHub and builds the static library with the Visual
    Studio installation, generator, toolset and release flags of the Coin-OR build
    (windows_toolset.ps1: the newest Visual Studio with the C++ tools, clang-cl when available,
    /MD /O2 ...), with MI_OVERRIDE=OFF: the library defines only the mi_* functions, never malloc or free.
    setup.py then compiles src/mimalloc_override.cpp (operator new/delete on top of mimalloc) into
    the extension, so the replacement covers the extension's own C++ allocations (fast-sddp, Clp,
    CoinUtils) and nothing else in the Python process.

    The prefix then holds include\mimalloc*.h and lib\mimalloc.lib; setup.py finds them when
    FSDDP_MIMALLOC names the prefix. A stamp file makes an identical second run a no-op.

.PARAMETER Prefix
    Install prefix (default: $env:MIMALLOC_PREFIX, else $env:COIN_PREFIX\mimalloc, else
    C:\coin\mimalloc).

.PARAMETER Toolset
    "auto" (default: ClangCL if installed, else MSVC with a warning), "ClangCL" (required: the
    script stops if the installation lacks the clang components; the Windows wheels use it) or
    "MSVC".

.PARAMETER VsInstance
    Installation directory of the Visual Studio to build with (default: the newest installation
    with the x64 C++ tools, prereleases included; see windows_toolset.ps1).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File build\build_mimalloc_windows.ps1
    powershell -ExecutionPolicy Bypass -File build\build_mimalloc_windows.ps1 -Toolset ClangCL
    $env:FSDDP_MIMALLOC = "C:\coin\mimalloc"; python setup.py build_ext --inplace
#>

param(
    [string]$Prefix = $(if ($env:MIMALLOC_PREFIX) { $env:MIMALLOC_PREFIX }
                        elseif ($env:COIN_PREFIX) { Join-Path $env:COIN_PREFIX "mimalloc" }
                        else { "C:\coin\mimalloc" }),
    [string]$Toolset = "auto",
    [string]$VsInstance = "",
    [switch]$Rebuild,
    [string]$Tag = "v3.4.5",
    [string]$WorkDir = (Join-Path $env:TEMP "fsddp-mimalloc")
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_toolset.ps1")
$vs = Get-FsddpVisualStudio $VsInstance
$Toolset = Resolve-FsddpToolset $Toolset $vs
$flags = Get-FsddpReleaseFlags

function Invoke-Checked {
    param([string]$What, [scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

$stamp = Join-Path $Prefix "share\fsddp-mimalloc-stamp"
$stampText = "mimalloc=$Tag kind=static-no-override toolset=$Toolset vs=$($vs.Version) flags=$flags"
if (-not $Rebuild -and (Test-Path $stamp) -and ((Get-Content $stamp -Raw).Trim() -eq $stampText)) {
    Write-Host "mimalloc already built in $Prefix ($stampText); -Rebuild rebuilds"
    exit 0
}

Write-Host "=== mimalloc static build (Windows)"
Write-Host "  release  $Tag"
Write-Host "  prefix   $Prefix"
Write-Host "  toolset  $Toolset (Visual Studio $($vs.Version), $($vs.Path))"
Write-Host "  flags    $flags"

if (Test-Path $WorkDir) { Remove-Item $WorkDir -Recurse -Force }
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
$src = Join-Path $WorkDir "mimalloc"
New-Item -ItemType Directory -Path $src -Force | Out-Null
$tgz = Join-Path $WorkDir "mimalloc.tar.gz"
$url = "https://github.com/microsoft/mimalloc/archive/refs/tags/$Tag.tar.gz"
Write-Host "  downloading $url"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Invoke-WebRequest -Uri $url -OutFile $tgz -UseBasicParsing
# The tar.exe of Windows (bsdtar); a GNU tar from Git for Windows would read "C:\..." as a remote
# host specification.
$tar = Join-Path $env:SystemRoot "System32\tar.exe"
Invoke-Checked "unpacking mimalloc" { & $tar -xzf $tgz -C $src --strip-components=1 }

$prefixFwd = $Prefix.Replace('\', '/')
# mimalloc compiles its C sources as C++ with MSVC and clang-cl, so both flag variables are set.
$cmakeArgs = @(Get-FsddpCMakeGeneratorArgs $vs $Toolset) + @(
    # mimalloc derives its release configuration (library name, MI_BUILD_RELEASE) from this even
    # with the multi-configuration Visual Studio generator.
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_INSTALL_PREFIX=$prefixFwd",
    "-DCMAKE_INSTALL_LIBDIR=lib",
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
    "-DCMAKE_C_FLAGS_RELEASE=$flags",
    "-DCMAKE_CXX_FLAGS_RELEASE=$flags /EHsc",
    "-DMI_OVERRIDE=OFF",
    "-DMI_BUILD_SHARED=OFF",
    "-DMI_BUILD_STATIC=ON",
    "-DMI_BUILD_OBJECT=OFF",
    "-DMI_BUILD_TESTS=OFF",
    "-DMI_INSTALL_TOPLEVEL=ON"
)
Write-Host "  generator $($cmakeArgs[1])"

$bld = Join-Path $WorkDir "build"
Invoke-Checked "configure mimalloc" { cmake -S $src -B $bld @cmakeArgs }
Invoke-Checked "build mimalloc" { cmake --build $bld --config Release --parallel }
foreach ($old in @("include\mimalloc.h", "include\mimalloc-new-delete.h", "lib\mimalloc.lib")) {
    $p = Join-Path $Prefix $old
    if (Test-Path $p) { Remove-Item $p -Force }
}
Invoke-Checked "install mimalloc" { cmake --install $bld --config Release }

New-Item -ItemType Directory -Path (Join-Path $Prefix "share") -Force | Out-Null
Set-Content -Path $stamp -Value $stampText

Write-Host ""
Write-Host "=== Installed" -ForegroundColor Green
Get-ChildItem (Join-Path $Prefix "lib") -Filter "*.lib" | ForEach-Object { Write-Host "  $($_.FullName)" }
