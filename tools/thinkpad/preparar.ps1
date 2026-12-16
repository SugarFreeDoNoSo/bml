# Windows x64. Prepare the private, disposable backend and WebView2 SDK.
# The model downloads are separate so a source-only check needs no weights.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$revision='0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9'
if (-not (Test-Path -LiteralPath 'llama')) {
    git init --quiet llama
    if ($LASTEXITCODE) {throw 'No se pudo crear la copia local de llama.cpp'}
}
if (-not (Test-Path -LiteralPath 'llama/.git' -PathType Container)) {
    throw 'Se esperaba una copia independiente de llama.cpp en llama/.'
}
$head=git -C llama rev-parse --verify --quiet HEAD
if (-not $head) {
    git -C llama -c core.longpaths=true fetch --depth=1 https://github.com/ggml-org/llama.cpp.git $revision
    if ($LASTEXITCODE) {throw 'Error al descargar llama.cpp'}
    git -C llama -c core.longpaths=true checkout --detach FETCH_HEAD
    if ($LASTEXITCODE) {throw 'Error al extraer llama.cpp'}
}
if ((git -C llama rev-parse HEAD) -ne $revision) {throw 'Revision de llama.cpp incorrecta'}
$dir=Join-Path $PSScriptRoot 'tools\webview'
$archive=Join-Path $dir 'wv.nupkg'
$version='1.0.4402.50'
$sha='CE932A5FC2E49A050839434EEC3D31F8FF0B7CB8E2FFCC79CB541B256F4B1F2B'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    $url="https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/microsoft.web.webview2.$version.nupkg"
    curl.exe -fsSL --retry 3 -o "$archive.partial" $url
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$archive.partial").Hash -ne $sha) {
        throw 'Fallo de descarga o SHA-256 de WebView2'
    }
    Move-Item -LiteralPath "$archive.partial" -Destination $archive
}
if ((Get-FileHash -LiteralPath $archive).Hash -ne $sha){throw 'SHA-256 de WebView2 incorrecto'}
$zip=[IO.Compression.ZipFile]::OpenRead($archive)
try {
    foreach ($path in 'lib/net462/Microsoft.Web.WebView2.Core.dll','lib/net462/Microsoft.Web.WebView2.WinForms.dll','build/native/x64/WebView2Loader.dll','LICENSE.txt','NOTICE.txt') {
        $item=$zip.GetEntry($path)
        if (-not $item){throw "No se encontro $path en WebView2"}
        [IO.Compression.ZipFileExtensions]::ExtractToFile($item,(Join-Path $dir $item.Name),$true)
    }
} finally { $zip.Dispose() }
Write-Output "Listos llama.cpp $revision y WebView2 $version"
