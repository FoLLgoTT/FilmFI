# Builds, tests and packs the FilmFI release ZIP; see "Release" in filter/README.md.
#   powershell -ExecutionPolicy Bypass -File tools\release.ps1 [-Draft]
param(
    [string]$BuildDir = 'C:\Build\FilmFI_release',
    [string]$CudaRoot = 'C:/SDK/CUDA/v13.5',
    [string]$TensorRtRoot = 'C:/SDK/TensorRT-RTX-1.8',
    [string]$TestData = 'C:\Build\FilmFI_testdata',
    [switch]$SkipTests,  # for work on this script; not possible with -Draft
    [switch]$Draft       # create a draft release on GitHub
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$cmake = 'C:\Program Files\Microsoft Visual Studio\18\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$out = Join-Path $BuildDir 'out'
$logs = Join-Path $BuildDir 'logs'

function Step($text) { Write-Host "== $text" }
# Runs a program with its output in a log file; stops the release if it fails. FILMFI_* variables of
# the calling shell do not reach it: they would point the tests to other DLLs, models or settings.
function Invoke-Logged($name, $exe, $arguments, $engines) {
    $log = Join-Path $logs "$name.log"
    $options = @{ FilePath = $exe; NoNewWindow = $true; PassThru = $true; RedirectStandardOutput = $log; RedirectStandardError = "$log.err" }
    if ($arguments) { $options.ArgumentList = $arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } } }
    $saved = @(Get-ChildItem Env: | Where-Object Name -match '^(FILMFI|GRAPHTEST)_')
    try {
        $saved | ForEach-Object { Remove-Item "Env:$($_.Name)" }
        if ($engines) { $env:FILMFI_ENGINES = $engines }
        $p = Start-Process @options
    } finally {
        $env:FILMFI_ENGINES = $null
        $saved | ForEach-Object { Set-Item "Env:$($_.Name)" $_.Value }
    }
    $null = $p.Handle  # keeps the exit code readable
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        Get-Content $log, "$log.err" -Tail 25 | Write-Host
        throw "$name failed (exit code $($p.ExitCode)), log: $log"
    }
    Write-Host "   ok  $name"
}
function Get-GitOutput { $r = & git -C $root @args; if ($LASTEXITCODE) { throw "git $args failed" }; $r }

$version = [regex]::Match((Get-Content "$root\filter\CMakeLists.txt" -Raw), 'project\(FilmFI VERSION (\d+\.\d+(\.\d+)?)').Groups[1].Value
if (-not $version) { throw 'no version in filter/CMakeLists.txt' }
$tag = "v$version"
$name = "FilmFI-$version"
Step "FilmFI $version"

function Assert-ReadyForDraft {
    if ($SkipTests) { throw '-Draft needs the tests' }
    if (Get-GitOutput status --porcelain) { throw 'uncommitted changes: commit them first' }
    if ((Get-GitOutput rev-parse --abbrev-ref HEAD) -ne 'main') { throw 'not on main' }
    Get-GitOutput fetch -q origin | Out-Null
    if ((Get-GitOutput rev-parse HEAD) -ne (Get-GitOutput rev-parse origin/main)) { throw 'main is not the same as origin/main: push or pull first' }
    if (Get-GitOutput ls-remote --tags origin "refs/tags/$tag") { throw "$tag exists already: raise the version" }
    $drafts = & gh release list --repo $repo --json tagName --jq '.[].tagName'
    if ($LASTEXITCODE) { throw 'gh release list failed' }
    if ($drafts -contains $tag) { throw "a release or draft $tag exists already" }
}
if ($Draft) {
    $repo = [regex]::Match((Get-GitOutput remote get-url origin), 'github\.com[:/](.+?)(\.git)?$').Groups[1].Value
    Assert-ReadyForDraft
    $commit = Get-GitOutput rev-parse HEAD
}

New-Item -ItemType Directory -Force $out, $logs | Out-Null
# out\ holds only files of a run that got through: those of the last run go first.
$file = if ($SkipTests) { "$name-untested" } else { $name }
Get-ChildItem $out -File | Where-Object { $_.Name -match "^$([regex]::Escape($name))(-untested)?\.(zip|zip\.sha256|pdb)$" } | Remove-Item

Step 'Build'
Invoke-Logged 'configure' $cmake @('-S', "$root\filter", '-B', $BuildDir, '-G', 'Visual Studio 18 2026', '-A', 'x64',
    '-T', "cuda=$CudaRoot", "-DTENSORRT_ROOT=$TensorRtRoot", '-DFILMFI_RELEASE=ON')
Invoke-Logged 'build' $cmake @('--build', $BuildDir, '--config', 'Release', '--parallel')
$bin = Join-Path $BuildDir 'Release'
$built = (Get-Item "$bin\filmfi.ax").VersionInfo.FileVersion
if ($built -ne $version) { throw "filmfi.ax has version $built" }

if (-not $SkipTests) {
    Step 'Tests'
    $env:PATH = (Join-Path $TensorRtRoot 'bin') + ';' + $env:PATH
    Invoke-Logged 'scheduler' "$bin\filmfi_scheduler_test.exe" @()
    Invoke-Logged 'policy' "$bin\filmfi_policy_test.exe" @("$TestData\policy_ref.txt")
    $sets = @(Get-ChildItem "$TestData\ref" -Directory)
    if (-not $sets) { throw "no reference sets in $TestData\ref" }
    foreach ($set in $sets) {
        Invoke-Logged "core_$($set.Name)" "$bin\filmfi_core_test.exe" @('--ref', $set.FullName, '--onnx', "$root\models\onnx",
            '--engines', "$BuildDir\engines", '--bench', '0')
    }
}

Step 'ZIP'
$stage = Join-Path $BuildDir 'stage'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
$dir = Join-Path $stage $name
New-Item -ItemType Directory "$dir\models", "$dir\licenses" | Out-Null
Copy-Item "$bin\filmfi.ax" $dir
foreach ($f in 'tensorrt_rtx_1_8.dll', 'tensorrt_onnxparser_rtx_1_8.dll') {
    $sig = Get-AuthenticodeSignature "$TensorRtRoot\bin\$f"
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'NVIDIA') { throw "$f has no valid NVIDIA signature" }
    Copy-Item "$TensorRtRoot\bin\$f" $dir
}
# The models are not in the repository: only the files with these checksums belong to this version.
foreach ($line in Get-Content "$PSScriptRoot\models.sha256") {
    if ($line -notmatch '^([0-9a-f]{64})  (\S+)$') { throw "tools\models.sha256: unexpected line '$line'" }
    $sum, $f = $Matches[1], $Matches[2]
    Copy-Item "$root\models\onnx\$f" "$dir\models"
    if ((Get-FileHash "$dir\models\$f" -Algorithm SHA256).Hash -ne $sum) {
        throw "models\onnx\$f is not the file in tools\models.sha256: export it again, or update the checksum for a new model"
    }
}
foreach ($f in 'ifrnetl_enc.onnx', 'ifrnetl_flow.onnx') { if (-not (Test-Path "$dir\models\$f")) { throw "$f is missing in tools\models.sha256" } }
# Text files with Windows line ends, for Notepad.
function Copy-Text($from, $to) {
    $text = [IO.File]::ReadAllText($from) -replace "`r`n", "`n" -replace "`n", "`r`n"
    [IO.File]::WriteAllText($to, $text.Replace('@VERSION@', $version), (New-Object Text.UTF8Encoding $false))
}
Copy-Text "$PSScriptRoot\README-release.txt" "$dir\README.txt"
Copy-Text "$root\LICENSE" "$dir\LICENSE.txt"
Copy-Text "$root\LICENSES.txt" "$dir\licenses\LICENSES.txt"
Copy-Text "$root\third_party\baseclasses\LICENSE" "$dir\licenses\DirectShow BaseClasses.txt"
Copy-Text "$root\python\filmvfi\ifrnet_arch\LICENSE" "$dir\licenses\IFRNet.txt"
Copy-Text "$TensorRtRoot\doc\Acknowledgements.txt" "$dir\licenses\TensorRT for RTX - acknowledgements.txt"
# No paths of this computer in what is passed on.
$ax = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes("$dir\filmfi.ax"))
foreach ($p in $root, $BuildDir, $TensorRtRoot, $CudaRoot, $env:USERPROFILE) {
    foreach ($v in $p, $p.Replace('/', '\'), $p.Replace('\', '/')) {
        $wide = [Text.Encoding]::GetEncoding(28591).GetString([Text.Encoding]::Unicode.GetBytes($v))
        if ($ax.IndexOf($v, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or $ax.IndexOf($wide, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            throw "filmfi.ax contains the local path $v"
        }
    }
}
$zip = Join-Path $BuildDir 'packed.zip'  # gets its name in out\ after the last test
if (Test-Path $zip) { Remove-Item $zip }
Invoke-Logged 'zip' "$env:SystemRoot\System32\tar.exe" @('-a', '-c', '-f', $zip, '-C', $stage, $name)

if (-not $SkipTests) {
    Step 'Test of the unpacked ZIP'
    $try = Join-Path $BuildDir 'unpacked'
    if (Test-Path $try) { Remove-Item $try -Recurse -Force }
    New-Item -ItemType Directory $try | Out-Null
    Invoke-Logged 'unzip' "$env:SystemRoot\System32\tar.exe" @('-x', '-f', $zip, '-C', $try)
    Copy-Item "$bin\filmfi_graphtest.exe" "$try\$name"
    $engines = "$try\engines"
    foreach ($clip in 'uhd', 'fhd') {
        Invoke-Logged "zip_rate_$clip" "$try\$name\filmfi_graphtest.exe" @('rate', "$TestData\$clip.mkv", '--frames', '240') $engines
    }
    Invoke-Logged 'zip_compare' "$try\$name\filmfi_graphtest.exe" @('compare', "$TestData\uhd.mkv", '--frames', '120') $engines
    if (-not (Get-ChildItem $engines -Filter *.engine)) { throw 'the unpacked filter built no engines' }
}

Move-Item $zip "$out\$file.zip"
$zip = "$out\$file.zip"
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$zip.sha256", "$hash  $file.zip`n")
$pdb = "$out\$file.pdb"  # for crash reports; stays here
Copy-Item "$bin\filmfi.pdb" $pdb

if ($Draft) {
    Step 'Draft release on GitHub'
    Assert-ReadyForDraft
    if ((Get-GitOutput rev-parse HEAD) -ne $commit) { throw 'HEAD has changed during the release build' }
    # Kept apart from out\, which the next run clears: only this PDB fits crash reports of this release.
    $kept = Join-Path $BuildDir "published\$tag"
    New-Item -ItemType Directory -Force $kept | Out-Null
    Copy-Item $zip, "$zip.sha256", $pdb $kept -Force
    & gh release create $tag $zip "$zip.sha256" --repo $repo --draft --target $commit --title "FilmFI $version" --generate-notes
    if ($LASTEXITCODE) { throw 'gh release create failed' }
}
Step ("Done: $zip ({0:N0} MB, SHA-256 $hash)" -f ((Get-Item $zip).Length / 1MB))
