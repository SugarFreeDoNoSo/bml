using System;
using System.Collections.Generic;
using System.IO;
using System.Drawing;
using System.Text;
using System.Diagnostics;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;

// Private integration target. Calls only the embedded page and the dedicated
// inference worker. No desktop input, clipboard calls or network connections.
internal sealed partial class ChatWindow {
    float ScaleDpi() {using(var g=CreateGraphics()){return g.DpiX;}}
    string testDir;
    readonly bool layout=Array.IndexOf(Environment.GetCommandLineArgs(),"--layout")>=0;
    readonly bool compare=Array.IndexOf(Environment.GetCommandLineArgs(),"--motores")>=0;
    readonly List<string> checks=new List<string>();
    void Checkpoint(string data) {
        checks.Add(data);
        File.WriteAllLines(Path.Combine(testDir,layout?"ventana.log":compare?"motores.log":"interfaz.log"),checks.ToArray(),Encoding.UTF8);
    }
    async Task<string> JS(string expr){return await ui.ExecuteScriptAsync(expr);}
    async Task Ensure(string assertion,string label){
        var result=await JS("Boolean("+assertion+")");
        if(result!="true")throw new Exception(label+" result="+result+" "+(await JS("document.body.innerText")));
        Checkpoint("OK "+label);
    }
    async Task Until(string expr,int seconds){
        var watch=Stopwatch.StartNew();
        do{
            if(await JS("Boolean("+expr+")")=="true")return;
            await Task.Delay(100);
        }while(watch.Elapsed.TotalSeconds<seconds);
        throw new Exception("Tiempo agotado en "+expr+" "+await JS("document.body.innerText"));
    }
    async Task Snap(string filename) {
        await Task.Delay(250);
        using(var output=File.Create(Path.Combine(testDir,filename+".png"))){
            await ui.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,output);
        }
        Checkpoint("PNG "+filename+" "+await JS("[innerWidth,innerHeight,devicePixelRatio]"));
    }
    async Task Ask(string question){
        await JS("field.value="+json.Serialize(question)+";field.dispatchEvent(new Event('input'));$('send').click()");
        await Until("!!active || !$('notice').hidden",8);
    }
    async Task SwitchTo(string id){
        int pid=worker==null?0:worker.Id;
        await JS("$('choose').value='"+id+"';$('choose').dispatchEvent(new Event('change'))");
        await Until("!loaded && !cancelling && current==='"+id+"' && $('choose').value===current",8);
        await Ensure("!$('choose').disabled && $('resident').textContent==='—' && $('rows').textContent==='—'","cambio de modelo a "+id);
        if(pid>0){
            await Task.Delay(250);
            bool gone=false;
            try { using(var child=Process.GetProcessById(pid)){gone=child.HasExited;} }
            catch(ArgumentException){gone=true;}
            if(!gone)throw new Exception("El proceso anterior sigue activo.");
            Checkpoint("OK motor anterior cerrado "+pid);
        }
    }
    async Task VerifyTurn(string id,int historySize){
        await Until("!active",160);
        await Ensure("current==='"+id+"' && info.model===current && history.length==="+historySize+
            " && info.generated>0 && info.readBytes===0 && info.readOps===0 && info.pages===info.pinnedPages && info.pages>0 && !info.mmap && !info.lazy && info.kib===32 && $('resident').textContent==='100 %' && !$('choose').disabled && $('notice').hidden",
            "todos los pesos en RAM y sin lecturas del motor en "+id);
        if(id=="27B")await Ensure("info.avxRows===0 && info.ggmlRows===info.rows && info.rows>0 && info.kernel==='ggml' && $('kernel').textContent==='GGML'","Bonsai Q2_0 por GGML");
        else await Ensure("info.avxRows>0 && info.ggmlRows>0 && info.avxRows+info.ggmlRows===info.rows && info.kernel==='avx2' && $('kernel').textContent==='AVX2'","BMLX Q4_K con AVX2 y Q5_K con GGML");
        Checkpoint(await JS("({reply:history.at(-1).text,info})"));
    }
    async Task VerifyStock(string kind,int n){
        await Until("!active && !cancelling",130);
        await Ensure("engine==='"+kind+"' && history.length==="+n+" && info.kernel==='stock' && info.kib===0 && info.avxRows===0 && info.projections===0 && info.pages>0 && info.pages===info.pinnedPages && info.readBytes===0 && info.readOps===0 && $('resident').textContent==='100 %' && $('notice').hidden",
            "grafo estándar y memoria íntegra en "+kind);
        await Ensure(kind=="native"?"info.repacked===168 && $('blockValue').textContent==='Nativa'":"info.repacked===0 && $('blockValue').textContent==='AVX2'","configuración de "+kind);
        Checkpoint(await JS("({reply:history.at(-1).text,info})"));
    }
    async Task CompareEngines(){
        await Ensure("tabs.length===3 && engine==='bmlx' && tabs[0].getAttribute('aria-pressed')==='true'","selector de motores");
        await JS("document.querySelector('[data-prompt]').click()");
        await Until("active && loaded",30);
        await VerifyTurn("4B",2);
        await JS("window.beforeAnswer={q:history[0].text,text:history[1].text,n:info.input};field.value='Mi siguiente pregunta';field.dispatchEvent(new Event('input'));feed.querySelector('button.compare').click()");
        await Until("active && engine==='llama'",15);
        await JS("window.comparisonTurn=active");
        await Ensure("tabs.every(b=>b.disabled) && !active.wasLoaded && active.original && active.maximum===128","comparación desde cero con el mismo máximo");
        await VerifyStock("llama",2);
        await Ensure("info.input===beforeAnswer.n && history[0].text===beforeAnswer.q && field.value==='Mi siguiente pregunta' && history[1].text===comparisonTurn.text && feed.querySelectorAll('.entry').length===1 && feed.querySelectorAll('.author').length===2 && feed.querySelectorAll('.comparison tr').length===3","pregunta única, dos respuestas, dos mediciones y borrador intacto");
        await JS("field.value='';field.dispatchEvent(new Event('input'));bottom()");
        await Snap("Comparacion");
        await Ensure("scroller.scrollWidth<=scroller.clientWidth+1 && feed.querySelector('.comparison').scrollWidth<=feed.querySelector('.comparison').clientWidth+1","tabla de comparación completa");
        await Ask("Resúmelo en una sola frase corta.");
        await VerifyStock("llama",4);
        await Ensure("info.reused>0 && history[3].text.length>1","continuación con el segundo motor");
        await JS("$('new').click();$('clear').click()");
        await Until("!history.length&&!cancelling",10);
        await JS("tabs[2].click()");
        await Until("engine==='native'&&!cancelling",10);
        await SwitchTo("9B");
        await Ask("¿Cuál es la capital de Chile? Responde solo con su nombre.");
        await VerifyStock("native",2);
        await Ensure("history[1].text.includes('Santiago') && $('rows').textContent==='168'","llama.cpp nativo con 9B");
        await Snap("Nativo");
        await JS("feed.querySelector('button.compare').click()");
        await Until("active && engine==='bmlx' && loaded",25);
        await JS("$('stop').click()");
        await Until("!active&&!loaded&&!cancelling",10);
        await Ensure("history.length===2 && history[1].text.includes('Santiago') && feed.querySelectorAll('.assistant').length===1 && !feed.querySelector('button.compare').disabled","cancelación de comparación sin perder la primera respuesta");
        await JS("feed.querySelector('button.compare').click()");
        await Until("!!active",12);
        await VerifyTurn("9B",2);
        await Ensure("history[1].text.includes('Santiago') && feed.querySelectorAll('.comparison tr').length===3","comparación inversa desde llama.cpp nativo");
        await Snap("Comparacion9B");
        Checkpoint("FIN");Close();
    }
    async Task VerifyBench(){
        await JS("$('results').click()");
        await Ensure("$('bench').open && $('suite').value==='igual' && $('bars').children.length===3 && !loaded && !active && $('bench').scrollWidth<=$('bench').clientWidth+1","resultados sin cargar pesos");
        await Snap("Resultados");
        await Ensure("(()=>{let n=0;for(const [suite,groups] of Object.entries(observations)){"+
                "$('suite').value=suite;$('suite').dispatchEvent(new Event('change'));"+
                "for(let col=0;col<3;col++){measures[col].click();"+
                "const lines=[...document.querySelectorAll('.benchLine b')], vals=Object.values(groups).flatMap(q=>q.map(x=>x[col]));"+
                "if(measure!==col||measures[col].getAttribute('aria-pressed')!=='true'||lines.length!==vals.length||!lines.every((x,i)=>x.textContent===fmt(vals[i],2)+(col?' s':' t/s')))return false;"+
                "if($('bench').scrollWidth>$('bench').clientWidth+1 || $('bench').scrollHeight>$('bench').clientHeight+1)return false;n++}}return n===15})()",
                "cinco pruebas y tres métricas con sus valores originales");
        await JS("$('suite').value='tarjetas';$('suite').dispatchEvent(new Event('change'));measures[2].click()");
        await Snap("Tiempos");
        await JS("$('suite').value='igual';$('suite').dispatchEvent(new Event('change'));measures[0].click();$('bench').querySelector('[data-close]').click()");
        await Ensure("!$('bench').open && !loaded && !active && engine==='bmlx' && history.length===0","cerrar resultados sin cambiar de chat");
    }
    async Task RunChecks(){
        testDir=Path.Combine(home,"pruebas");
        try{
            Checkpoint("Inicio "+DateTime.Now.ToString("s"));
            await Until("document.getElementById('status') && typeof ready!=='undefined' && ready",20);
            var factor=ScaleDpi()/96.0;
            var desk=new Size((int)(1200*factor),(int)(780*factor));
            ClientSize=desk;
            await Snap("Inicio");
            await Ensure("current==='4B' && $('choose').options.length===3 && !loaded && !active && $('send').disabled && $('resident').textContent==='—'","inicio sin pesos");
            await Ensure("scroller.scrollHeight<=scroller.clientHeight+1 && panel.scrollHeight<=panel.clientHeight+1 && panel.scrollWidth<=panel.clientWidth+1","ajuste del chat y del panel de escritorio");
            if(layout)await VerifyBench();
            ClientSize=new Size((int)(800*factor),(int)(580*factor));
            await Snap("Compacta");
            await Ensure("document.body.classList.contains('fold') && scroller.scrollWidth<=scroller.clientWidth+1 && scroller.scrollHeight<=scroller.clientHeight+1","inicio compacto");
            await JS("$('panelButton').click()");
            await Ensure("panel.clientWidth>0 && document.querySelector('main').inert","panel compacto");
            await JS("$('closePanel').click()");
            ClientSize=new Size((int)(550*factor),(int)(475*factor));
            await Task.Delay(200);
            await Ensure("document.querySelector('header').scrollWidth<=innerWidth && $('composer').scrollWidth<innerWidth && !$('choose').disabled","ventana mínima");
            if(layout){
                await JS("$('results').click()");
                await Ensure("$('bench').open && $('bench').scrollWidth<=$('bench').clientWidth+1","gráfico en ventana mínima");
                await JS("$('bench').close()");
                foreach(var width in new[]{568,580,621,661,681,751,811,941,1031,1101}){
                    ClientSize=new Size((int)(width*factor),(int)(600*factor));
                    await Task.Delay(140);
                    await Ensure("document.querySelector('header').scrollWidth<=innerWidth+1 && $('panelButton').getBoundingClientRect().right<=innerWidth+1 && $('results').getBoundingClientRect().width>0","barra superior en "+width);
                }
            }
            ClientSize=desk;
            await Task.Delay(200);
            await Ensure("!document.querySelector('main').inert && !document.body.classList.contains('fold')","restaurar escritorio");
            if(layout){Checkpoint("FIN");Close();return;}
            if(compare){await CompareEngines();return;}
            await JS("document.querySelector('[data-prompt]').click()");
            await Until("active && loaded",20);
            await Ensure("$('choose').disabled && $('resident').textContent==='100 %'","bloqueo de cambios al generar");
            await VerifyTurn("4B",2);
            await Snap("Respuesta4B");
            await JS("$('details').click()");
            await Ensure("$('info').open && $('facts').textContent.includes('Páginas fijadas') && $('facts').textContent.includes('0 B') && $('info').scrollWidth<=$('info').clientWidth+1","detalles de residencia");
            await Snap("Memoria4B");
            await JS("$('info').close()");
            await Ask("Resume tu respuesta en una frase breve.");
            await VerifyTurn("4B",4);
            Checkpoint("Estado de contexto "+await JS("info.reused"));
            await JS("field.value='Mi borrador';field.dispatchEvent(new Event('input'))");
            await SwitchTo("9B");
            await Ensure("history.length===4 && field.value==='Mi borrador' && $('cpu').textContent.includes('Q4_K_S')","cambio conserva mensajes y borrador");
            await Ask("¿Cuál es la capital de Chile? Responde solo con el nombre.");
            await VerifyTurn("9B",6);
            await Ensure("history.at(-1).text.includes('Santiago') && info.reused===0 && feed.querySelectorAll('.author')[2].textContent.includes('9B')","respuesta 9B con historial rearmado");
            await Snap("Cambio9B");
            await JS("$('release').click()");
            await Until("!loaded && !cancelling && $('release').disabled",8);
            await Ensure("history.length===6 && $('resident').textContent==='—'","liberación manual");
            await JS("$('new').click();$('clear').click()");
            await Until("!history.length && feed.hidden && !cancelling",8);
            await JS("document.querySelector('[data-prompt]').click()");
            await VerifyTurn("9B",2);
            await Snap("Respuesta9B");
            await JS("$('details').click()");
            await Snap("Memoria9B");
            await JS("$('info').close()");
            await SwitchTo("27B");
            await Ensure("history.length===2 && $('kernel').textContent==='GGML' && $('cpu').textContent.includes('Q2_0')","distinción del kernel de Bonsai");
            await JS("$('new').click();$('clear').click()");
            await Until("!history.length && feed.hidden && !cancelling",8);
            await Ask("¿Cuál es la capital de Chile? Responde solo con su nombre.");
            await VerifyTurn("27B",2);
            await Ensure("history[1].text.includes('Santiago')","respuesta de Bonsai");
            await Snap("Bonsai");
            await Until("!loaded && !cancelling",IdleSeconds+12);
            await Ensure("history.length===2 && $('resident').textContent==='—' && $('ram').textContent==='—'","liberación automática sin perder chat");
            await SwitchTo("4B");
            await Ask("Escribe una lista numerada de 60 animales.");
            await Until("active && info.generated>=2",60);
            await JS("$('stop').click()");
            await Until("!active && !loaded && !cancelling",8);
            await Ensure("feed.innerText.includes('interrumpida') && !$('choose').disabled","detener y liberar RAM");
            Checkpoint("FIN");
            Close();
        }catch(Exception e){
            Checkpoint("FALLO "+e.ToString());
            Fatal(e.ToString());
        }
    }
}
