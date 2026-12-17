# Valida la serie publicada sin cargar los pesos ni ejecutar otros motores.
[CmdletBinding()]
param(
    [string]$Serie=(Join-Path $PSScriptRoot 'serie.jsonl'),
    [ValidateRange(1,6)][int]$Rondas=6
)
$ErrorActionPreference='Stop'
$rows=@(Get-Content -LiteralPath $Serie -Encoding utf8|ForEach-Object {$_|ConvertFrom-Json})
if($rows.Count -ne $Rondas*4){throw 'Faltan resultados de la serie.'}
function Get-BmlxMedian([double[]]$Values){
    $s=@($Values|Sort-Object)
    $i=[Math]::Floor($s.Count/2)
    if($s.Count%2){return $s[$i]}
    return ($s[$i-1]+$s[$i])/2
}
$expected=@('BC','CB','CB','BC','BC','CB')
$k=0
for($i=0;$i -lt $Rondas;$i++){
    foreach($engine in $expected[$i].ToCharArray()){
        $native=($engine -eq 'B')
        $name=if($native){'bmlx'}else{'llama.cpp'}
        foreach($turn in 1,2){
            $d=$rows[$k++]
            if($d.round -ne ($i+1) -or $d.engine -ne $name -or $d.order -ne $expected[$i] -or
               $d.turn -ne $turn -or $d.input -ne 65 -or $d.generated -ne 48 -or
               $d.reused -ne 0 -or $d.forced -eq $native -or $d.matches -lt 0 -or $d.matches -gt 48 -or
               $d.firstMs -le 0 -or $d.firstMs -ge $d.totalMs -or $d.rate -le 0 -or
               $d.limit -gt 7.5GB -or $d.ram -le 0 -or $d.ram -gt $d.limit -or
               $d.sha256 -notmatch '^[0-9a-f]{64}$'){
                throw "Registro incoherente en la fila $k."
            }
            if($native){
                if($d.experts -ne 35344 -or $d.pairs -ne 4707 -or $d.matches -ne 48){
                    throw 'La ruta nativa no coincide con el control.'
                }
            }elseif($d.experts -or $d.pairs){throw 'El control usó expertos del operador BMLX.'}
        }
    }
}
foreach($name in 'bmlx','llama.cpp'){
    $runs=@($rows | Where-Object engine -eq $name)
    if(@($runs.sha256|Sort-Object -Unique).Count -ne 1){throw 'Se cambió el ejecutable entre rondas.'}
    foreach($turn in 1,2){
        $group=@($runs|Where-Object turn -eq $turn)
        $range=$group.rate|Measure-Object -Minimum -Maximum
        [pscustomobject]@{
            Motor=$name;Consulta=$turn;N=$group.Count
            PrimerTokenS=[math]::Round((Get-BmlxMedian $group.firstMs)/1000,3)
            TokensPorSegundo=[math]::Round((Get-BmlxMedian $group.rate),3)
            Min=[math]::Round($range.Minimum,3);Max=[math]::Round($range.Maximum,3)
            TotalS=[math]::Round((Get-BmlxMedian $group.totalMs)/1000,3)
            RealS=[math]::Round((Get-BmlxMedian $group.wallMs)/1000,3)
        }
    }
}
