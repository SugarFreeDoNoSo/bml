param([switch]$SoloInterfaz,[switch]$Pruebas)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$env:Path="$PWD\tools\w64devkit\bin;"+$env:Path
$csc="$env:SystemRoot\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not $SoloInterfaz) {
    $flags=@('-std=c++17','-O3','-DNDEBUG','-DBMLX_WORKERS=16','-Iram/src','-Iport','-Illama/ggml/include','-Illama/include','-Illama/src','-Illama/vendor')
    $libs=@('build/src/libllama.a','-Wl,--start-group','build/ggml/src/ggml.a','build/ggml/src/ggml-cpu.a','build/ggml/src/ggml-base.a','-Wl,--end-group','-static','-lpsapi','-s')
    g++.exe @flags ram\src\engine.cpp -o ram/MotorRAM.exe @libs
    if($LASTEXITCODE){throw 'Error al compilar el motor'}
    if(-not(Test-Path -LiteralPath 'ram\cpu\src\libllama.a')){ & .\ram\comparacion\compilar-llama.ps1 }
    $native=@('ram/cpu/src/libllama.a','-Wl,--start-group','ram/cpu/ggml/src/ggml.a','ram/cpu/ggml/src/ggml-cpu.a','ram/cpu/ggml/src/ggml-base.a','-Wl,--end-group','-fopenmp','-static','-lpsapi','-s')
    g++.exe @flags -DLLAMA_PURO ram\src\engine.cpp -o ram/MotorLlama.exe @native
    if($LASTEXITCODE){throw 'Error al compilar llama.cpp'}
    if($Pruebas) {
        g++.exe @flags -DBENCH_RAM ram/src/engine.cpp -o ram/pruebas/medir.exe @libs
        if($LASTEXITCODE){throw 'Error al compilar el comparador'}
        g++.exe @flags ram/pruebas/peso.cpp -o ram/pruebas/peso.exe @libs
        if($LASTEXITCODE){throw 'Error al compilar la prueba de memoria'}
    }
}
foreach ($file in 'Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll','WebView2Loader.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path 'ram' $file))) {
        Copy-Item -LiteralPath (Join-Path 'tools/webview' $file) -Destination .\ram
    }
}
if (-not (Test-Path -LiteralPath 'ram\src\app.ico')) {
    & $csc /nologo /out:ram\pruebas\Icono.exe /r:System.Drawing.dll ram\src\Icono.cs
    if($LASTEXITCODE){throw 'Icono'}
    & .\ram\pruebas\Icono.exe ram\src\app.ico
    if($LASTEXITCODE){throw 'Icono'}
}
$opt=@('/nologo','/platform:x64','/target:winexe','/codepage:65001','/optimize+','/win32icon:ram\src\app.ico',
       '/r:System.Windows.Forms.dll','/r:System.Drawing.dll','/r:System.Web.Extensions.dll',
       '/r:ram\Microsoft.Web.WebView2.Core.dll','/r:ram\Microsoft.Web.WebView2.WinForms.dll',
       '/resource:ram\src\ui.html,ui.html','/resource:ram\src\ui.css,ui.css','/resource:ram\src\ui.js,ui.js',
       '/resource:ram\src\mediciones.json,mediciones.json')
if ($Pruebas) {
    & $csc @opt /define:DEMO_TEST /out:ram\Verificar.exe ram\src\App.cs ram\pruebas\Interfaz.cs
} else {
    & $csc @opt '/out:ram\BMLX - Modelos en RAM.exe' ram\src\App.cs
}
if($LASTEXITCODE){throw 'Error al compilar la interfaz'}
