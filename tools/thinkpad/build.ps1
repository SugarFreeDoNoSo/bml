param([string]$Python="python.exe",[switch]$TestOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8='1'
$env:Path="$PWD\tools\py\cmake\data\bin;$PWD\tools\py\bin;$PWD\tools\w64devkit\bin;"+$env:Path
& $python port.py
if($LASTEXITCODE){throw 'port'}
cmake -S llama -B build -G Ninja -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG -ffunction-sections -fdata-sections" "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG"
if($LASTEXITCODE){throw 'configure'}
cmake --build build --target llama -j5
if($LASTEXITCODE){throw 'build llama'}
$flags=@('-std=c++17','-O3','-DBMLX_WORKERS=16','-Iport','-Illama/ggml/include','-Illama/include','-Illama/src')
$libs=@('-Wl,--start-group','build/ggml/src/ggml.a','build/ggml/src/ggml-cpu.a','build/ggml/src/ggml-base.a','-Wl,--end-group','-static','-lpsapi')
g++.exe @flags port/test_l1.cpp -o test_l1.exe @libs
if($LASTEXITCODE){throw 'build test'}
.\test_l1.exe | Tee-Object -FilePath parity.log
if($LASTEXITCODE){throw 'kernel parity'}
if(!$TestOnly){
    g++.exe @flags experts.cpp -o experts.exe @libs
    if($LASTEXITCODE){throw 'build resident expert test'}
    g++.exe @flags bench.cpp -o bench.exe build/src/libllama.a @libs
    if($LASTEXITCODE){throw 'build benchmark'}
}
