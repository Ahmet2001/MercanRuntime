param(
    [string]$BuildDir = "",
    [string]$DistDir = "",
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $root 'build/windows-x64' }
if (-not $DistDir) { $DistDir = Join-Path $root 'dist/mercan-windows-x86_64' }
$git = (Get-Command git.exe -ErrorAction Stop).Source
$gitBash = Join-Path (Split-Path (Split-Path $git -Parent) -Parent) 'bin/bash.exe'
if (-not (Test-Path $gitBash)) { throw 'Git for Windows Bash is needed for source builds only.' }
$oldTarget = $env:CARGO_TARGET_DIR
try {
    Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
    Push-Location $root
    try {
        & $gitBash scripts/prepare_llama.sh
        if ($LASTEXITCODE -ne 0) { throw "prepare_llama failed ($LASTEXITCODE)" }
        $sdkTests = if ($SkipTests) { 'OFF' } else { 'ON' }
        $configure = @('-S', $root, '-B', $BuildDir, '-G', 'Visual Studio 17 2022', '-A', 'x64', "-DMERCAN_LLAMA_DIR=$root/build/_deps/llama-src", '-DMERCAN_BUILD_SHARED=OFF', "-DMERCAN_BUILD_SDK_TESTS=$sdkTests", '-DMERCAN_GULEC_PREVIEW=ON', '-DGGML_CUDA=OFF', '-DGGML_OPENMP=OFF')
        & cmake @configure
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }
        & cmake --build $BuildDir --config Release --parallel 2
        if ($LASTEXITCODE -ne 0) { throw "Windows build failed ($LASTEXITCODE)" }
        if (-not $SkipTests) {
            & ctest --test-dir $BuildDir -C Release --output-on-failure
            if ($LASTEXITCODE -ne 0) { throw "CTest failed ($LASTEXITCODE)" }
            $fixture = Join-Path $BuildDir ('G' + [char]0x00fc + 'le' + [char]0x00e7 + ' deneme/model.mercan')
            & python (Join-Path $root 'tests/make_gulec_vmtp_fixture.py') $fixture
            if ($LASTEXITCODE -ne 0) { throw "Synthetic fixture generation failed ($LASTEXITCODE)" }
            & (Join-Path $BuildDir 'Release/mercan-vmtp-mapping-test.exe') $fixture
            if ($LASTEXITCODE -ne 0) { throw "Native mapping test failed ($LASTEXITCODE)" }
        }
        & cmake --install $BuildDir --config Release --prefix $DistDir
        if ($LASTEXITCODE -ne 0) { throw "Install failed ($LASTEXITCODE)" }
        $exe=Join-Path $DistDir 'bin/mercan.exe'
        & $exe --version
        if ($LASTEXITCODE -ne 0) { throw "Installed executable failed ($LASTEXITCODE)" }
        & $exe arch list
        if ($LASTEXITCODE -ne 0) { throw "Architecture registry failed ($LASTEXITCODE)" }
        & $exe tokenizer list
        if ($LASTEXITCODE -ne 0) { throw "Tokenizer registry failed ($LASTEXITCODE)" }
        $zip = "$DistDir.zip"
        Compress-Archive -Path (Join-Path $DistDir '*') -DestinationPath $zip -Force
        $sha=(Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        "$sha  $([IO.Path]::GetFileName($zip))" | Set-Content -LiteralPath "$zip.sha256" -Encoding ascii
        Write-Host "MERCAN_WINDOWS_PACKAGE $zip"
    } finally { Pop-Location }
} finally {
    if ($null -ne $oldTarget) { $env:CARGO_TARGET_DIR=$oldTarget }
}
