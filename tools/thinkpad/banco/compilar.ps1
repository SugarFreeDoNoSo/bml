param(
    [string]$Destino=$PSScriptRoot,
    [string]$Python='python',
    [switch]$SoloInterfaz,
    [switch]$Pruebas
)
$ErrorActionPreference='Stop'
$Destino=[IO.Path]::GetFullPath($Destino)
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    foreach($dir in @($Destino,(Join-Path $Destino 'pruebas'))){
        if(!(Test-Path -LiteralPath $dir)){New-Item -ItemType Directory -Path $dir | Out-Null}
    }
    $env:Path="$PWD\tools\w64devkit\bin;"+$env:Path
    if(!$SoloInterfaz){
        & $Python port.py
        if($LASTEXITCODE){throw 'No se pudo preparar BMLX'}
        $flags=@('-std=c++17','-O3','-DNDEBUG','-DBMLX_WORKERS=16','-Iport','-Ibanco/src','-Idemo/src',
                 '-Illama/ggml/include','-Illama/include','-Illama/src','-Illama/vendor')
        $gg=@('-Wl,--start-group','build/ggml/src/ggml.a','build/ggml/src/ggml-cpu.a',
              'build/ggml/src/ggml-base.a','-Wl,--end-group','-static','-lpsapi','-lbcrypt','-s')
        $libs=@('build/src/libllama.a')+$gg
        g++.exe @flags banco/src/compile.cpp -o banco/bmlx-compile-win.exe @gg
        if($LASTEXITCODE){throw 'Error al construir el compilador del banco'}
        g++.exe @flags -DBMLX_SSD demo/src/engine.cpp -o "$Destino\MotorBanco.exe" @libs
        if($LASTEXITCODE){throw 'Error al compilar el motor'}
        if($Pruebas){
            g++.exe @flags banco/pruebas/paridad.cpp -o banco/pruebas/paridad.exe @libs
            if($LASTEXITCODE){throw 'Error al compilar la prueba de paridad'}
            g++.exe @flags -DBMLX_SSD -DBMLX_TEST_ISOLATE -Ibanco/pruebas demo/src/engine.cpp -o banco/pruebas/aislar.exe @libs
            if($LASTEXITCODE){throw 'Error al compilar la prueba de aislamiento'}
            & $Python ram/comparacion/qwen4.py --preparar
            if($LASTEXITCODE){throw 'No se pudo preparar el control'}
            g++.exe @flags ram/comparacion/medir-q4.cpp -o banco/pruebas/medir-original.exe @libs
            if($LASTEXITCODE){throw 'Error al compilar el control'}
            g++.exe @flags -DBMLX_SSD ram/comparacion/medir-q4.cpp -o banco/pruebas/medir-banco.exe @libs
            if($LASTEXITCODE){throw 'Error al compilar el ensayo BMLX'}
        }
    }
    foreach($file in 'Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll','WebView2Loader.dll'){
        Copy-Item -LiteralPath (Join-Path 'tools/webview' $file) -Destination $Destino
    }
    $csc="$env:SystemRoot\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if(!(Test-Path -LiteralPath 'demo\src\app.ico')){
        & $csc /nologo /out:demo\pruebas\Icono.exe /r:System.Drawing.dll demo\src\Icono.cs
        if($LASTEXITCODE){throw 'No se pudo preparar el icono'}
        & .\demo\pruebas\Icono.exe demo\src\app.ico
        if($LASTEXITCODE){throw 'No se pudo crear el icono'}
    }
    $opt=@('/nologo','/platform:x64','/target:winexe','/codepage:65001','/optimize+','/win32icon:demo\src\app.ico',
           '/r:System.Windows.Forms.dll','/r:System.Drawing.dll','/r:System.Web.Extensions.dll',
           '/r:tools\webview\Microsoft.Web.WebView2.Core.dll','/r:tools\webview\Microsoft.Web.WebView2.WinForms.dll',
           '/resource:demo\src\ui.html,ui.html','/resource:demo\src\ui.css,ui.css','/resource:demo\src\ui.js,ui.js',
           '/resource:banco\src\bank.js,bank.js','/resource:banco\src\bank.css,bank.css',
           '/resource:banco\pruebas\medianas.json,medianas.json')
    & $csc @opt /define:BMLX_SSD "/out:$Destino\Qwen 4 - Banco BMLX.exe" demo\src\App.cs
    if($LASTEXITCODE){throw 'Error al compilar la interfaz'}
    if($Pruebas){
        & $csc @opt '/define:BMLX_SSD;DEMO_TEST' "/out:$Destino\Verificar.exe" demo\src\App.cs demo\pruebas\Interfaz.cs
        if($LASTEXITCODE){throw 'Error al compilar la prueba de interfaz'}
    }
} finally {
    Pop-Location
}
