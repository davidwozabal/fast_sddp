# Shared by build_coin_windows.ps1 and build_mimalloc_windows.ps1 (dot-sourced): the Visual
# Studio installation, the CMake generator and toolset, and the release flags of the static
# libraries fast-sddp links on Windows.
#
# Visual Studio: the newest installation with the x64 C++ tools, prereleases included, whatever its
# version (vswhere). setuptools selects the extension's compiler with the same query, and setup.py
# takes clang-cl from that installation, so the libraries and the extension are compiled by one
# compiler version. The CMake generator is the Visual Studio generator of that installation's major
# version, as the CMake on the PATH names it ("Visual Studio 17 2022", "Visual Studio 18 2026",
# ...), pinned to the installation with CMAKE_GENERATOR_INSTANCE; a CMake older than the Visual
# Studio has no such generator and the build stops with a message saying so.
#
# Toolset: ClangCL (clang-cl, the components "C++ Clang Compiler for Windows" and "MSBuild support
# for LLVM (clang-cl) toolset", preinstalled on GitHub's Windows runners) when that installation
# has them, else MSVC with a warning (-Toolset auto, the default of the scripts). -Toolset ClangCL
# requires them and stops without (the Windows wheels), -Toolset MSVC takes MSVC. clang-cl
# produces faster Clp code than MSVC.
#
# Flags: they go into CMAKE_<LANG>_FLAGS_RELEASE, which CMake places after CMAKE_<LANG>_FLAGS;
# with cl-style options the last flag wins, so nothing later can lower the optimization level.
#   /O2           clang-cl: its -O3 (plus /Oi /Ot /Oy); MSVC: maximize speed. /O3 is never used:
#                 clang-cl ignores it ("argument unused"), and alone it leaves the code at -O0.
#   /Ob3          most aggressive inlining (MSVC 2019+; clang-cl: -finline-functions)
#   /Oi /Ot /Oy   intrinsics, favour speed, no frame pointers (implied by /O2, kept explicit)
#   /GS-          no stack buffer security checks in the hot loops
#   /MD           dynamic C runtime, the one Python extensions use
# No link-time optimization here (/GL or -flto): the archives stay ordinary COFF objects that any
# linker and any clang version can consume. build_coin_windows.ps1 adds -flto=thin (archived with
# llvm-lib) and the profile flags only for the variants COIN_LTO=1 and COIN_PGO, which setup.py
# requests for the fastest build with clang-cl.

$FsddpVcTools = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
$FsddpClangComponents = @("Microsoft.VisualStudio.Component.VC.Llvm.Clang",
                          "Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset")

# Runs vswhere with the given arguments and returns its non-empty output lines.
function Invoke-FsddpVswhere {
    param([string[]]$Arguments)
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw ("vswhere.exe not found ($vswhere): Visual Studio 2019 or newer (or its Build " +
               "Tools) with the C++ workload is required")
    }
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { $out = & $vswhere @Arguments 2>$null } finally { $ErrorActionPreference = $saved }
    return @($out | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
}

# The Visual Studio installation of the build: the given one (-VsInstance of the scripts: setup.py
# passes the installation of the MSVC that setuptools selected, CMake that of its generator or
# developer prompt), else the newest with the x64 C++ tools. Returns Path, Version
# (installationVersion), Major and HasClangCL (both clang components installed).
function Get-FsddpVisualStudio {
    param([string]$Instance = "")
    if ($Instance) {
        $select = @("-path", $Instance.TrimEnd('\', '/'))
        $what = "the Visual Studio installation $Instance"
    } else {
        $select = @("-latest", "-products", "*", "-prerelease", "-requires", $FsddpVcTools)
        $what = "a Visual Studio installation with the x64 C++ tools"
    }
    $path = @(Invoke-FsddpVswhere ($select + @("-property", "installationPath")))
    if ($path.Count -eq 0) {
        throw ("$what not found (vswhere); install Visual Studio or its Build Tools with the " +
               "'Desktop development with C++' workload")
    }
    $version = @(Invoke-FsddpVswhere ($select + @("-property", "installationVersion")))
    $withVc = @(Invoke-FsddpVswhere @("-products", "*", "-prerelease", "-requires", $FsddpVcTools,
                                      "-property", "installationPath"))
    if ($withVc -notcontains $path[0]) { throw "$($path[0]) has no x64 C++ tools" }
    $withClang = @(Invoke-FsddpVswhere (@("-products", "*", "-prerelease", "-requires", $FsddpVcTools) +
                                        $FsddpClangComponents + @("-property", "installationPath")))
    $v = if ($version.Count -gt 0) { $version[0] } else { "0" }
    return [pscustomobject]@{
        Path       = $path[0]
        Version    = $v
        Major      = [int]($v.Split('.')[0])
        HasClangCL = ($withClang -contains $path[0])
    }
}

function Resolve-FsddpToolset {
    param([string]$Requested, $VisualStudio)
    if ($Requested -eq "auto") {
        if ($VisualStudio.HasClangCL) { return "ClangCL" }
        Write-Warning ("Visual Studio $($VisualStudio.Version) in $($VisualStudio.Path) lacks the " +
                       "components 'C++ Clang Compiler for Windows' and 'MSBuild support for LLVM " +
                       "(clang-cl) toolset'; building with MSVC (slower LP solves)")
        return "MSVC"
    }
    if ($Requested -notin @("ClangCL", "MSVC")) {
        throw "unknown toolset '$Requested' (auto, ClangCL or MSVC)"
    }
    if ($Requested -eq "ClangCL" -and -not $VisualStudio.HasClangCL) {
        throw ("toolset ClangCL requested, but Visual Studio $($VisualStudio.Version) in " +
               "$($VisualStudio.Path) lacks its clang components")
    }
    return $Requested
}

# CMake arguments that select the Visual Studio generator of the installation, x64, and the toolset.
function Get-FsddpCMakeGeneratorArgs {
    param($VisualStudio, [string]$Toolset)
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        throw "cmake not found on the PATH (CMake 3.18 or newer is required)"
    }
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $caps = (& cmake -E capabilities 2>$null) -join "`n"
        $cmakeVersion = "$(@(& cmake --version 2>$null)[0])".Trim()
    } finally { $ErrorActionPreference = $saved }
    $names = @([regex]::Matches($caps, '"name"\s*:\s*"(Visual Studio [0-9]+ [0-9]+)"') |
               ForEach-Object { $_.Groups[1].Value })
    $generator = $names | Where-Object { $_ -match "^Visual Studio $($VisualStudio.Major) " } | Select-Object -First 1
    if (-not $generator) {
        throw ("$cmakeVersion has no generator for Visual Studio $($VisualStudio.Major) " +
               "($($VisualStudio.Version) in $($VisualStudio.Path)); install a newer CMake " +
               "(its Visual Studio generators: $($names -join ', '))")
    }
    $result = @("-G", $generator, "-A", "x64",
                "-DCMAKE_GENERATOR_INSTANCE=$($VisualStudio.Path.Replace('\', '/'))")
    if ($Toolset -eq "ClangCL") { $result += @("-T", "ClangCL") }
    return $result
}

function Get-FsddpReleaseFlags {
    param([switch]$Native)
    $flags = "/MD /O2 /Ob3 /Oi /Ot /Oy /GS- /DNDEBUG"
    if ($Native) { $flags += " /arch:AVX2" }
    return $flags
}
