<#
.SYNOPSIS
    Builds CoinUtils and Clp as static release libraries on Windows and installs them into a prefix.

.DESCRIPTION
    Builds the versions pinned in build/coin_versions.txt (the same file the Unix build reads):
    takes the sources from local files or downloads them from github.com/coin-or, replaces their
    build systems with the CMake files in build/cmake_overlays/ and builds static libraries with
    the dynamic C runtime (/MD), the runtime Python extensions use. The prefix then holds
    include/coin/*.hpp and lib/CoinUtils.lib, lib/Clp.lib. setup.py and CMakeLists.txt run this
    script themselves when no COIN_PREFIX is given.

    Compiler: the newest Visual Studio installation with the x64 C++ tools, whatever its version
    (vswhere), through the Visual Studio generator of that version (windows_toolset.ps1); clang-cl
    (toolset ClangCL) when the installation has its clang components, else MSVC with a warning
    (-Toolset selects one explicitly); no developer prompt is needed.
    Flags: /MD /O2 /Ob3 /Oi /Ot /Oy /GS- /EHsc /DNDEBUG in CMAKE_CXX_FLAGS_RELEASE (the reasons
    are in windows_toolset.ps1). By default the Coin libraries hold ordinary objects that any
    linker can consume.

    Variants for the fastest build (clang-cl, toolset ClangCL only; setup.py sets them for the
    build of the extension, as for build_coin_unix.sh):
      COIN_LTO=1                    ThinLTO bitcode (-flto=thin), archived with llvm-lib, so that
                                    lld-link optimizes across Clp and fast_sddp.
      COIN_PGO=generate             instrumented for profile-guided optimization
                                    (-fprofile-instr-generate).
      COIN_PGO=use:<file.profdata>  optimized with a merged profile (-fprofile-instr-use).
    The stamp records the variant (for a profile its hash, not its path), and the prefix name gets
    -lto, -pgogen or -pgo.

    A stamp file <prefix>\share\fsddp-coin-stamp records versions, toolset, flags and a hash of
    the build recipe (this script, windows_toolset.ps1 and the CMake overlays); an identical
    request is a no-op (cheap with a cached prefix in CI), and its hash names the
    repository-local prefix. -Rebuild forces a rebuild.

    Sources, searched in this order (environment variables): COINUTILS_SRC / CLP_SRC (a tarball,
    a git clone holding the ref, exported with "git archive", or a source tree); COIN_SRC_DIR (a
    tarball <Repo>-<ref>.tar.gz, the ref with "/" replaced by "-", or a directory <Repo>\ as
    above); the download cache <COIN_ROOT>\src; a download from github.com/coin-or unless
    COIN_OFFLINE=1.

.PARAMETER Prefix
    Install prefix. Default: $env:COIN_PREFIX, else the repository-local prefix of these settings,
    <COIN_ROOT>\<variant>-<native|portable>-<key> with COIN_ROOT = $env:COIN_ROOT or .coin in the
    repository and <key> a hash of the stamp.

.PARAMETER Toolset
    "auto" (default: ClangCL if installed, else MSVC with a warning), "ClangCL" (required: the
    script stops if the installation lacks the clang components; the Windows wheels use it) or
    "MSVC".

.PARAMETER VsInstance
    Installation directory of the Visual Studio to build with (default: the newest installation
    with the x64 C++ tools, prereleases included; see windows_toolset.ps1).

.PARAMETER Native
    Adds /arch:AVX2. Only for builds that run on the build machine (never for wheels, see
    docs/dev/BUILDING.md, "Performance-relevant build choices").

.PARAMETER Variant
    Variant of build/coin_versions.txt (default: $env:COIN_VARIANT, else the file's default).

.PARAMETER CoinUtilsRef
    Overrides the CoinUtils ref of the variant (default: $env:COINUTILS_REF): a release tag or a
    full commit hash. The prefix name then starts with "custom". -ClpRef likewise for Clp.

.PARAMETER PrintPrefix
    Prints the prefix and exits without building.

.PARAMETER PrintStamp
    Prints the stamp text of these settings and exits without building.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File build\build_coin_windows.ps1
    powershell -ExecutionPolicy Bypass -File build\build_coin_windows.ps1 -Prefix C:\coin
#>

param(
    [string]$Prefix = "",
    [string]$Toolset = "auto",
    [string]$VsInstance = "",
    [switch]$Native,
    [switch]$Rebuild,
    [string]$Variant = "",
    [string]$CoinUtilsRef = "",
    [string]$ClpRef = "",
    [string]$WorkDir = "",
    [switch]$PrintPrefix,
    [switch]$PrintStamp
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Overlays = Join-Path $PSScriptRoot "cmake_overlays"
$VersionsFile = Join-Path $PSScriptRoot "coin_versions.txt"
# The printed prefix or stamp must be the only output (setup.py and CMake read it).
if ($PrintPrefix -or $PrintStamp) { $WarningPreference = "SilentlyContinue" }

# Runs a native command, shows its output and stops on a non-zero exit code.
function Invoke-Checked {
    param([string]$What, [scriptblock]$Command)
    & $Command | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

# Runs a native command whose stderr is redirected: Windows PowerShell 5.1 turns redirected stderr
# lines into errors, which "Stop" would make fatal.
function Invoke-Native {
    param([scriptblock]$Command)
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $saved }
}

# ------------------------------------------------------------------------------------------------
# Pinned versions
# ------------------------------------------------------------------------------------------------
$pins = @{}
foreach ($line in (Get-Content $VersionsFile)) {
    $t = $line.Trim()
    if ($t -eq "" -or $t.StartsWith("#")) { continue }
    $fields = @($t -split '\s+')
    if (-not $pins.ContainsKey($fields[0])) { $pins[$fields[0]] = $fields }
}
if (-not $Variant) { $Variant = $env:COIN_VARIANT }
if (-not $Variant) {
    if (-not $pins.ContainsKey("default")) { throw "no default variant in $VersionsFile" }
    $Variant = $pins["default"][1]
}
if ($Variant -eq "default" -or -not $pins.ContainsKey($Variant) -or $pins[$Variant].Count -lt 3) {
    throw "variant '$Variant' is not in $VersionsFile"
}
$pinCoinUtils = $pins[$Variant][1]
$pinClp = $pins[$Variant][2]
if (-not $CoinUtilsRef) { $CoinUtilsRef = $env:COINUTILS_REF }
if (-not $CoinUtilsRef) { $CoinUtilsRef = $pinCoinUtils }
if (-not $ClpRef) { $ClpRef = $env:CLP_REF }
if (-not $ClpRef) { $ClpRef = $pinClp }
$label = $Variant
if ($CoinUtilsRef -ne $pinCoinUtils -or $ClpRef -ne $pinClp) { $label = "custom" }
foreach ($ref in @($CoinUtilsRef, $ClpRef)) {
    if ($ref -notmatch '^[A-Za-z0-9._/-]+$') { throw "invalid ref '$ref'" }
}

# ------------------------------------------------------------------------------------------------
# Visual Studio, toolset, flags, stamp, prefix
# ------------------------------------------------------------------------------------------------
. (Join-Path $PSScriptRoot "windows_toolset.ps1")
$vs = Get-FsddpVisualStudio $VsInstance
$Toolset = Resolve-FsddpToolset $Toolset $vs
$flags = (Get-FsddpReleaseFlags -Native:$Native) + " /EHsc"
$vsVersion = $vs.Version
$tuning = if ($Native) { "native" } else { "portable" }

# Variants (COIN_LTO, COIN_PGO, see the description above). $extraFlags join $flags in the build;
# the stamp names them in a line of its own, which plain builds do not have, so that their stamp,
# key and prefix stay those of earlier versions of this script.
$extraFlags = ""
$stampExtra = @()
$pgoProfile = ""
$llvmBin = Join-Path $vs.Path "VC\Tools\Llvm\x64\bin"
$coinLto = "$env:COIN_LTO".Trim().ToLower()
if ($coinLto -in @("1", "thin")) {
    if ($Toolset -ne "ClangCL") { throw "COIN_LTO=1 needs the toolset ClangCL (clang-cl), not $Toolset" }
    if (-not (Test-Path (Join-Path $llvmBin "llvm-lib.exe"))) {
        throw "COIN_LTO=1 needs llvm-lib.exe in $llvmBin (Visual Studio's clang components)"
    }
    $extraFlags += " -flto=thin"
    $stampExtra += "lto=thin"
    $tuning += "-lto"
} elseif ($coinLto -notin @("", "0")) {
    throw "COIN_LTO must be 0 or 1, not '$env:COIN_LTO'"
}
$coinPgo = "$env:COIN_PGO".Trim()
if ($coinPgo -eq "generate") {
    if ($Toolset -ne "ClangCL") { throw "COIN_PGO needs the toolset ClangCL (clang-cl), not $Toolset" }
    $extraFlags += " -fprofile-instr-generate"
    $stampExtra += "pgo=generate"
    $tuning += "-pgogen"
} elseif ($coinPgo.StartsWith("use:")) {
    if ($Toolset -ne "ClangCL") { throw "COIN_PGO needs the toolset ClangCL (clang-cl), not $Toolset" }
    $pgoProfile = $coinPgo.Substring(4)
    if (-not (Test-Path $pgoProfile -PathType Leaf)) { throw "COIN_PGO: the profile $pgoProfile does not exist" }
    # The flag is added in the build, with a copy of the profile in the work directory.
    $stampExtra += "pgo=use:" + (Get-FileHash -Algorithm SHA256 $pgoProfile).Hash.ToLower().Substring(0, 16)
    $tuning += "-pgo"
} elseif ($coinPgo) {
    throw "COIN_PGO must be empty, 'generate' or 'use:<file.profdata>', not '$coinPgo'"
}

# The build recipe: this script, the toolset helper and the CMake overlays, so that a changed
# build step or overlay gets a new prefix as well.
$sha = [Security.Cryptography.SHA256]::Create()
$recipeFiles = @($PSCommandPath, (Join-Path $PSScriptRoot "windows_toolset.ps1")) +
               @(Get-ChildItem -Path $Overlays -Recurse -File | Sort-Object FullName | ForEach-Object { $_.FullName })
$recipeBytes = New-Object System.IO.MemoryStream
foreach ($f in $recipeFiles) {
    $b = [IO.File]::ReadAllBytes($f)
    $recipeBytes.Write($b, 0, $b.Length)
}
$recipe = (-join ($sha.ComputeHash($recipeBytes.ToArray()) | ForEach-Object { $_.ToString("x2") })).Substring(0, 10)

$stampLines = @("CoinUtils=$CoinUtilsRef", "Clp=$ClpRef", "toolset=$Toolset vs=$vsVersion",
                "flags=$flags", "recipe=$recipe")
if ($stampExtra.Count -gt 0) { $stampLines += "variant=" + ($stampExtra -join " ") }
$stampText = $stampLines -join "`n"
$hash = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($stampText + "`n"))
$key = (-join ($hash | ForEach-Object { $_.ToString("x2") })).Substring(0, 10)
$name = "$label-$tuning-$key"
$coinRoot = if ($env:COIN_ROOT) { $env:COIN_ROOT } else { Join-Path $RepoRoot ".coin" }
if (-not $Prefix) {
    $Prefix = if ($env:COIN_PREFIX) { $env:COIN_PREFIX } else { Join-Path $coinRoot $name }
}
if ($PrintPrefix) { Write-Output $Prefix; exit 0 }
if ($PrintStamp) { Write-Output $stampText; exit 0 }

$Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)
$stamp = Join-Path $Prefix "share\fsddp-coin-stamp"
$current = $null
if (Test-Path $stamp) { $current = ("$(Get-Content $stamp -Raw)" -replace "`r", "").Trim() }
$haveLibs = (Test-Path (Join-Path $Prefix "lib\Clp.lib")) -and (Test-Path (Join-Path $Prefix "lib\CoinUtils.lib"))
if (-not $Rebuild -and $current -eq $stampText -and $haveLibs) {
    Write-Host "Coin-OR $CoinUtilsRef / $ClpRef already built in $Prefix; -Rebuild rebuilds"
    exit 0
}
# A Coin-OR installation that this script did not make (no stamp) is never replaced silently.
if (-not $Rebuild -and $null -eq $current -and ((Test-Path (Join-Path $Prefix "lib\Clp.lib")) -or
        (Test-Path (Join-Path $Prefix "include\coin")))) {
    throw "$Prefix holds a Coin-OR installation that build_coin_windows.ps1 did not make; give another prefix or replace it with -Rebuild"
}

$tempWork = -not $WorkDir
if ($tempWork) {
    $WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("fsddp-coin-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
}
$WorkDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
if (Test-Path $WorkDir) { Remove-Item $WorkDir -Recurse -Force }
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
$downloadDir = Join-Path $coinRoot "src"
try {
    New-Item -ItemType Directory -Path $downloadDir -Force | Out-Null
} catch {
    $downloadDir = Join-Path $WorkDir "downloads"
    New-Item -ItemType Directory -Path $downloadDir -Force | Out-Null
}

$buildFlags = $flags + $extraFlags
if ($pgoProfile) {
    $profileCopy = Join-Path $WorkDir "coin.profdata"
    if ($profileCopy.Contains(" ")) {
        throw "COIN_PGO: the work directory must not contain spaces ($WorkDir; give -WorkDir)"
    }
    Copy-Item -Path $pgoProfile -Destination $profileCopy -Force
    $buildFlags += " -fprofile-instr-use=$($profileCopy.Replace('\', '/'))"
}

$clock = [Diagnostics.Stopwatch]::StartNew()
Write-Host "=== Coin-OR static build (Windows)"
Write-Host "  variant    $label $($stampExtra -join ' ')"
Write-Host "  CoinUtils  $CoinUtilsRef"
Write-Host "  Clp        $ClpRef"
Write-Host "  prefix     $Prefix"
Write-Host "  toolset    $Toolset (Visual Studio $vsVersion, $($vs.Path))"
Write-Host "  flags      $buildFlags"

# ------------------------------------------------------------------------------------------------
# Sources
# ------------------------------------------------------------------------------------------------
# The tar.exe of Windows (bsdtar); a GNU tar from Git for Windows would read "C:\..." as a remote
# host specification.
$tar = Join-Path $env:SystemRoot "System32\tar.exe"

function Get-TarballName {
    param([string]$Repo, [string]$Ref)
    return "$Repo-$($Ref.Replace('/', '-')).tar.gz"
}

# Release tags: the version in the tree's configure.ac must be the tag's version.
function Test-SourceVersion {
    param([string]$Repo, [string]$Ref, [string]$Tree)
    if (-not $Ref.StartsWith("releases/")) { return $true }
    $want = $Ref.Substring("releases/".Length)
    $have = ""
    $ac = Join-Path $Tree "configure.ac"
    if (Test-Path $ac) {
        $m = Select-String -Path $ac -Pattern '^AC_INIT\(\[[^\]]*\],\[([^\]]*)\]' | Select-Object -First 1
        if ($m) { $have = $m.Matches[0].Groups[1].Value }
    }
    if ($have -ne $want) {
        Write-Host "  ${Repo}: the source has version '$have', not $want"
        return $false
    }
    return $true
}

# Unpacks $Repo at $Ref from the local source $Src (tarball, git clone or source tree) into $Dest;
# $false if $Src cannot provide the ref.
function Use-CoinSource {
    param([string]$Repo, [string]$Ref, [string]$Src, [string]$Dest)
    if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force }
    New-Item -ItemType Directory -Path $Dest -Force | Out-Null
    if (Test-Path $Src -PathType Leaf) {
        Write-Host "  ${Repo} ${Ref}: $Src"
        & $tar -xzf $Src -C $Dest --strip-components=1 | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Host "  cannot unpack $Src"; return $false }
    } elseif (Test-Path (Join-Path $Src ".git")) {
        $rev = Invoke-Native { & git -C $Src rev-parse --verify --quiet "$Ref^{commit}" 2>$null }
        if (-not $rev) {
            $rev = Invoke-Native { & git -C $Src rev-parse --verify --quiet "refs/tags/$Ref^{commit}" 2>$null }
        }
        if (-not $rev) { Write-Host "  ${Repo}: the clone $Src does not contain $Ref"; return $false }
        $rev = "$(@($rev)[0])".Trim()
        Write-Host "  ${Repo} ${Ref}: git archive $rev of $Src"
        $archive = Join-Path $WorkDir "$Repo-export.tar"
        Invoke-Checked "git archive of $Src" { & git -C $Src archive --format=tar -o $archive $rev }
        Invoke-Checked "unpacking $archive" { & $tar -xf $archive -C $Dest }
    } elseif (Test-Path $Src -PathType Container) {
        Write-Host "  ${Repo} ${Ref}: source tree $Src (used as it is)"
        Copy-Item -Path (Join-Path $Src "*") -Destination $Dest -Recurse -Force
    } else {
        return $false
    }
    return (Test-SourceVersion $Repo $Ref $Dest)
}

function Save-CoinTarball {
    param([string]$Repo, [string]$Ref, [string]$Out)
    if ($Ref -match '^[0-9a-f]{40}$') {
        $url = "https://github.com/coin-or/$Repo/archive/$Ref.tar.gz"
    } else {
        $url = "https://github.com/coin-or/$Repo/archive/refs/tags/$Ref.tar.gz"
    }
    Write-Host "  downloading $url"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $part = "$Out.part"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    Move-Item -Path $part -Destination $Out -Force
}

# Places the source tree of $Repo at $Ref in $Dest: explicit source variable, then COIN_SRC_DIR,
# then the download cache, then a download.
function Get-CoinSource {
    param([string]$Repo, [string]$Ref, [string]$Dest)
    $var = "$($Repo.ToUpper())_SRC"
    $explicit = [Environment]::GetEnvironmentVariable($var)
    if ($explicit) {
        if (-not (Use-CoinSource $Repo $Ref $explicit $Dest)) { throw "$var=$explicit does not provide $Repo $Ref" }
        return
    }
    if ($env:COIN_SRC_DIR) {
        foreach ($cand in @((Join-Path $env:COIN_SRC_DIR (Get-TarballName $Repo $Ref)),
                            (Join-Path $env:COIN_SRC_DIR $Repo))) {
            if ((Test-Path $cand) -and (Use-CoinSource $Repo $Ref $cand $Dest)) { return }
        }
    }
    $cached = Join-Path $downloadDir (Get-TarballName $Repo $Ref)
    if ((Test-Path $cached) -and (Use-CoinSource $Repo $Ref $cached $Dest)) { return }
    if ($env:COIN_OFFLINE -eq "1") { throw "no local source of $Repo $Ref (COIN_OFFLINE=1; see COIN_SRC_DIR)" }
    Save-CoinTarball $Repo $Ref $cached
    if (-not (Use-CoinSource $Repo $Ref $cached $Dest)) { throw "the download of $Repo $Ref is not usable" }
}

Write-Host ""
Write-Host ">>> sources" -ForegroundColor Cyan
$srcRoot = Join-Path $WorkDir "src"
$roots = @{ CoinUtils = (Join-Path $srcRoot "CoinUtils"); Clp = (Join-Path $srcRoot "Clp") }
Get-CoinSource "CoinUtils" $CoinUtilsRef $roots["CoinUtils"]
Get-CoinSource "Clp" $ClpRef $roots["Clp"]

# Release tags hold project trees (<root>\<Package>\src), the master branches one package each
# (<root>\src); both packages must have the same layout.
$layouts = @()
$packageDirs = @{}
foreach ($pkg in @("CoinUtils", "Clp")) {
    $root = $roots[$pkg]
    if (Test-Path (Join-Path $root "$pkg\src")) {
        $layouts += "project"
        $packageDirs[$pkg] = Join-Path $root $pkg
    } elseif (Test-Path (Join-Path $root "src")) {
        $layouts += "package"
        $packageDirs[$pkg] = $root
    } else {
        throw "$pkg source in $root has no src directory"
    }
}
if ($layouts[0] -ne $layouts[1]) {
    throw "CoinUtils $CoinUtilsRef and Clp $ClpRef do not have the same source layout (a release pair or a master pair)"
}

# ------------------------------------------------------------------------------------------------
# Build into a staging prefix
# ------------------------------------------------------------------------------------------------
$stage = Join-Path $WorkDir "stage"
$stageFwd = $stage.Replace('\', '/')
$cmakeCommon = @(Get-FsddpCMakeGeneratorArgs $vs $Toolset) + @(
    "-DCMAKE_INSTALL_PREFIX=$stageFwd",
    "-DCMAKE_PREFIX_PATH=$stageFwd",
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
    "-DCMAKE_CXX_FLAGS_RELEASE=$buildFlags",
    "-DBUILD_SHARED_LIBS=OFF"
)
Write-Host "  generator  $($cmakeCommon[1])"
# Bitcode objects (COIN_LTO=1) must be archived by llvm-lib: lib.exe cannot read them. MSBuild
# takes the librarian from these properties, given on its command line so that they win.
$nativeToolArgs = @()
if ($stampExtra -contains "lto=thin") {
    $nativeToolArgs = @("--", "/p:LibToolExe=llvm-lib.exe", "/p:LibToolPath=$llvmBin")
    Write-Host "  archiver   $(Join-Path $llvmBin 'llvm-lib.exe')"
}

foreach ($pkg in @("CoinUtils", "Clp")) {
    Write-Host ""
    Write-Host ">>> $pkg" -ForegroundColor Cyan
    $root = $roots[$pkg]
    Copy-Item (Join-Path $Overlays "$pkg.cmake") (Join-Path $root "CMakeLists.txt") -Force
    $bld = Join-Path $WorkDir "build-$pkg"
    $extra = @("-DCOIN_SOURCE_DIR=$($packageDirs[$pkg].Replace('\', '/'))")
    if ($pkg -eq "Clp") { $extra += "-DCoinUtils_DIR=$stageFwd/lib/cmake/CoinUtils" }
    Invoke-Checked "configure $pkg" { cmake -S $root -B $bld @cmakeCommon @extra }
    # The release flags must have reached the project (the Visual Studio generator turns /O2
    # into <Optimization>MaxSpeed</Optimization>).
    $proj = Join-Path $bld "$pkg.vcxproj"
    if (-not (Select-String -Path $proj -Pattern 'MaxSpeed|/O2' -Quiet)) {
        throw "$proj does not compile with /O2"
    }
    Invoke-Checked "build $pkg" { cmake --build $bld --config Release --parallel @nativeToolArgs }
    Invoke-Checked "install $pkg" { cmake --install $bld --config Release }
}
foreach ($lib in @("CoinUtils.lib", "Clp.lib")) {
    if (-not (Test-Path (Join-Path $stage "lib\$lib"))) { throw "the build installed no $lib" }
}

# ------------------------------------------------------------------------------------------------
# Install into the prefix
# ------------------------------------------------------------------------------------------------
# The stamp says "incomplete" until the copy has finished: such a prefix is rebuilt by the next
# run. Only the Coin-OR files of an earlier installation are removed (mimalloc may live in
# <prefix>\mimalloc).
New-Item -ItemType Directory -Path (Join-Path $Prefix "share") -Force | Out-Null
[IO.File]::WriteAllText($stamp, "incomplete`n")
foreach ($d in @("include\coin", "include\coin-or", "lib\cmake\CoinUtils", "lib\cmake\Clp")) {
    $p = Join-Path $Prefix $d
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}
Get-ChildItem (Join-Path $Prefix "lib") -Filter "*.lib" -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^(lib)?(Clp|CoinUtils)\.lib$' } | Remove-Item -Force
$stageFull = (Get-Item $stage).FullName
foreach ($file in (Get-ChildItem $stageFull -Recurse -File)) {
    $rel = $file.FullName.Substring($stageFull.Length).TrimStart('\')
    $dst = Join-Path $Prefix $rel
    New-Item -ItemType Directory -Path (Split-Path $dst -Parent) -Force | Out-Null
    Copy-Item -Path $file.FullName -Destination $dst -Force
}
[IO.File]::WriteAllText($stamp, $stampText + "`n")
if ($tempWork) { Remove-Item $WorkDir -Recurse -Force -ErrorAction SilentlyContinue }

Write-Host ""
Write-Host "=== Installed in $([int]$clock.Elapsed.TotalSeconds) s" -ForegroundColor Green
Get-ChildItem (Join-Path $Prefix "lib") -Filter "*.lib" | ForEach-Object { Write-Host "  $($_.FullName)" }
Write-Host "  headers: $(Join-Path $Prefix 'include\coin')"
