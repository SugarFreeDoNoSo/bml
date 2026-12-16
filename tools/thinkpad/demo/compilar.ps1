param([switch]$SoloInterfaz,[switch]$Pruebas)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$env:Path="$PWD\tools\w64devkit\bin;"+$env:Path
$csc="$env:SystemRoot\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not $SoloInterfaz) {
    $flags=@('-std=c++17','-O3','-DNDEBUG','-DBMLX_WORKERS=16','-Iport','-Illama/ggml/include','-Illama/include','-Illama/src','-Illama/vendor')
    $libs=@('build/src/libllama.a','-Wl,--start-group','build/ggml/src/ggml.a','build/ggml/src/ggml-cpu.a','build/ggml/src/ggml-base.a','-Wl,--end-group','-static','-lpsapi','-s')
    g++.exe @flags demo\src\engine.cpp -o demo/MotorBMLX.exe @libs
    if($LASTEXITCODE){throw 'Error al compilar el motor'}
}
foreach ($file in 'Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll','WebView2Loader.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path 'demo' $file))) {
        Copy-Item -LiteralPath (Join-Path 'tools/webview' $file) -Destination .\demo
    }
}
if (-not (Test-Path -LiteralPath 'demo\src\app.ico')) {
    & $csc /nologo /out:demo\pruebas\Icono.exe /r:System.Drawing.dll demo\src\Icono.cs
    if($LASTEXITCODE){throw 'Icono'}
    & .\demo\pruebas\Icono.exe demo\src\app.ico
    if($LASTEXITCODE){throw 'Icono'}
}
$opt=@('/nologo','/platform:x64','/target:winexe','/codepage:65001','/optimize+','/win32icon:demo\src\app.ico',
       '/r:System.Windows.Forms.dll','/r:System.Drawing.dll','/r:System.Web.Extensions.dll',
       '/r:demo\Microsoft.Web.WebView2.Core.dll','/r:demo\Microsoft.Web.WebView2.WinForms.dll',
       '/resource:demo\src\ui.html,ui.html','/resource:demo\src\ui.css,ui.css','/resource:demo\src\ui.js,ui.js')
if ($Pruebas) {
    & $csc @opt /define:DEMO_TEST /out:demo\Verificar.exe demo\src\App.cs demo\pruebas\Interfaz.cs
} else {
    & $csc @opt '/out:demo\Qwen 4 - BMLX.exe' demo\src\App.cs
}
if($LASTEXITCODE){throw 'Error al compilar la interfaz'}
