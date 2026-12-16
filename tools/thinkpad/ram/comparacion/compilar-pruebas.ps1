param([switch]$SoloNativo)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent)
$env:Path="$PWD\tools\w64devkit\bin;"+$env:Path
$revision='0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9'
if ((git -C ram/ref rev-parse HEAD) -ne $revision -or (git -C ram/ref status --porcelain --untracked-files=no)) {
    throw 'Referencia no valida'
}
$flags=@('-std=c++17','-O3','-DNDEBUG','-DBMLX_WORKERS=16','-DBENCH_RAM','-DCOMPARATIVA','-Iram/src','-Iport','-Iram/ref/ggml/include','-Iram/ref/include','-Iram/ref/src','-Iram/ref/vendor')
$libs=@('ram/cpu/src/libllama.a','-Wl,--start-group','ram/cpu/ggml/src/ggml.a','ram/cpu/ggml/src/ggml-cpu.a','ram/cpu/ggml/src/ggml-base.a','-Wl,--end-group','-fopenmp','-static','-lpsapi','-s')
# Link directly against the unmodified library. No BMLX graph overrides.
g++.exe @flags -DLLAMA_PURO ram/src/engine.cpp -o ram/comparacion/llama.exe @libs
if($LASTEXITCODE){throw 'Referencia llama.cpp'}
# Replace only the graph object when measuring the optional local operator.
# Same compiler settings, headers, GGML and model loader as native llama.cpp.
g++.exe -std=c++17 -O3 -DNDEBUG -DGGML_USE_CPU -D_CRT_SECURE_NO_WARNINGS -Iram/ref/src -Iram/ref/include -Iram/cpu/src -Iram/ref/ggml/include -c llama/src/llama-graph.cpp -o ram/comparacion/operador.o
if($LASTEXITCODE){throw 'Operador local'}
g++.exe @flags -DNATIVO ram/src/engine.cpp ram/comparacion/operador.o -o ram/comparacion/nativo.exe @libs
if($LASTEXITCODE){throw 'Instrumentacion nativa'}
if(-not $SoloNativo){
    $generic=@('build/src/libllama.a','-Wl,--start-group','build/ggml/src/ggml.a','build/ggml/src/ggml-cpu.a','build/ggml/src/ggml-base.a','-Wl,--end-group','-static','-lpsapi','-s')
    g++.exe @flags ram/src/engine.cpp -o ram/comparacion/demo.exe @generic
    if($LASTEXITCODE){throw 'Instrumentacion local'}
    # Test-only build. It shares the AVX2 libraries with the original Qwen4 app.
    g++.exe @flags ram/comparacion/medir-q4.cpp -o ram/comparacion/medir-q4.exe @generic
    if($LASTEXITCODE){throw 'Instrumentacion Qwen 4'}
}
