# Ensayo opcional sobre los mismos 65 tokens de entrada y 48 de salida.
# Solo el control de llama.cpp necesita los GGUF y medir-original.exe.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Bmlx,
    [Parameter(Mandatory)][string]$Modelo,
    [Parameter(Mandatory)][string]$RaizControl,
    [Parameter(Mandatory)][string]$Salida,
    [string]$Control=(Join-Path $PSScriptRoot '..\..\banco\pruebas\medir-original.exe'),
    [ValidateRange(1,6)][int]$Rondas=6
)
$ErrorActionPreference='Stop'
$Bmlx=(Resolve-Path -LiteralPath $Bmlx).Path
$Modelo=(Resolve-Path -LiteralPath $Modelo).Path
$Control=(Resolve-Path -LiteralPath $Control).Path
$RaizControl=(Resolve-Path -LiteralPath $RaizControl).Path
$Salida=[IO.Path]::GetFullPath($Salida)
if(Test-Path -LiteralPath $Salida){throw 'El archivo de salida ya existe.'}
$ref=Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\..\banco\pruebas\serie.jsonl') -First 1 -Encoding utf8 | ConvertFrom-Json
if($ref.inputIds.Count -ne 65 -or $ref.ids.Count -ne 48){throw 'Referencia no válida.'}
$orderList=@('BC','CB','CB','BC','BC','CB')
function Read-EngineReply([Diagnostics.Process]$Process){
    $line=$Process.StandardOutput.ReadLine()
    if(!$line){throw 'El motor terminó sin respuesta.'}
    $row=$line|ConvertFrom-Json
    if($row.event -eq 'error'){throw $row.message}
    return $row
}
function Measure-EnginePair([int]$Round,[string]$Order,[string]$Engine){
    $info=[Diagnostics.ProcessStartInfo]::new()
    $native=$Engine -eq 'B'
    $info.FileName=if($native){$Bmlx}else{$Control}
    $info.WorkingDirectory=if($native){Split-Path $Bmlx -Parent}else{$RaizControl}
    $info.RedirectStandardInput=$true
    $info.RedirectStandardOutput=$true
    $info.StandardInputEncoding=[Text.UTF8Encoding]::new($false)
    $info.StandardOutputEncoding=[Text.UTF8Encoding]::new($false)
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    if($native){
        foreach($arg in @('--chat','--json','--max','48','--contexto','2048','--modelo',$Modelo)){
            $info.ArgumentList.Add($arg)
        }
    }
    $hash=(Get-FileHash -LiteralPath $info.FileName -Algorithm SHA256).Hash.ToLowerInvariant()
    $p=[Diagnostics.Process]::Start($info)
    try{
        if(!$native -and (Read-EngineReply $p).event -ne 'ready'){throw 'Control no preparado.'}
        foreach($turn in 1,2){
            if($native){
                if($turn -eq 2){$p.StandardInput.WriteLine('/nuevo')}
                $request=$ref.prompt
            }else{
                $request=@{op='generate';max=48;custom=$false;replay=$ref.ids;
                    messages=@(@{role='user';text=$ref.prompt})}|ConvertTo-Json -Depth 5 -Compress
            }
            $clock=[Diagnostics.Stopwatch]::StartNew()
            $p.StandardInput.WriteLine($request)
            do{$r=Read-EngineReply $p}while($r.event -ne 'done')
            $clock.Stop()
            if(($r.inputIds -join ',') -ne ($ref.inputIds -join ',') -or
               ($r.ids -join ',') -ne ($ref.ids -join ',') -or $r.reused -or
               $r.input -ne 65 -or $r.generated -ne 48 -or $r.rate -le 0 -or $r.limit -gt 7.5GB){
                throw 'El historial, los límites o los contadores no coinciden.'
            }
            if($native){
                if($r.experts -ne 35344 -or $r.pairs -ne 4707 -or $r.logits -ne 48){throw 'Ruta BMLX incorrecta.'}
                $matches=48
            }else{
                if($r.variant -ne 'stock' -or $r.experts -or !$r.teacherForced){throw 'Control incorrecto.'}
                $matches=0
                for($i=0;$i -lt 48;$i++){if($ref.ids[$i] -eq $r.predicted[$i]){$matches++}}
            }
            $data=[ordered]@{
                utc=[DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");round=$Round;order=$Order;turn=$turn
                engine=if($native){'bmlx'}else{'llama.cpp'}
                forced=(!$native);matches=$matches;input=$r.input;generated=$r.generated;reused=$r.reused
                firstMs=[math]::Round($r.first,3);totalMs=[math]::Round($r.elapsed,3)
                wallMs=$clock.ElapsedMilliseconds;rate=[math]::Round($r.rate,6)
                ram=$r.ram;limit=$r.limit;experts=$r.experts;pairs=$r.pairs;sha256=$hash
            }
            $data|ConvertTo-Json -Compress|Add-Content -LiteralPath $Salida -Encoding utf8NoBOM
            Write-Output "$Round  $Order  $Engine  $turn   $($data.rate) tokens/s   $($data.firstMs) ms"
        }
    }finally{
        if(!$p.HasExited){
            $p.StandardInput.Close()
            if(!$p.WaitForExit(30000)){$p.Kill();$p.WaitForExit()}
        }
        $p.Dispose()
    }
}
for($i=0;$i -lt $Rondas;$i++){
    $order=$orderList[$i]
    foreach($engine in $order.ToCharArray()){Measure-EnginePair ($i+1) $order $engine}
}
