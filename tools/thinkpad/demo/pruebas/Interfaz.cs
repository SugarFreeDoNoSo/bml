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
    readonly bool cards=Array.IndexOf(Environment.GetCommandLineArgs(),"--ejemplos")>=0;
    readonly List<string> checks=new List<string>();
    void Checkpoint(string data) {
        checks.Add(data);
        File.WriteAllLines(Path.Combine(testDir,cards?"ejemplos.log":"interfaz.log"),checks.ToArray(),Encoding.UTF8);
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
    async Task RunExamples(){
        for(int i=1;i<3;i++){
            string choice=i==1?"Python":"Valparaiso";
            await JS("field.value='Mi borrador';field.dispatchEvent(new Event('input'));document.querySelectorAll('[data-prompt]')["+i+"].click()");
            await Until("active && loaded",30);
            await Until("!active",150);
            await Ensure("history.length===2 && info.avxRows>0 && info.kib===32 && info.kernel==='avx2' && info.generated>2 && info.rate>0 && field.value==='Mi borrador'","ejemplo "+choice+" y borrador conservado");
            Checkpoint(await JS("JSON.stringify({reply:history[1].text,info})"));
            await JS("field.value='';field.dispatchEvent(new Event('input'))");
            await Snap(choice);
            await Ensure("scroller.scrollWidth<=scroller.clientWidth+1 && feed.scrollWidth<=feed.clientWidth+1","ancho del contenido en "+choice);
            if(i==1)await Ensure("!!feed.querySelector('pre code') && feed.querySelector('pre code').textContent.includes('def ')","render de código");
            if(i==2)await Ensure("feed.querySelectorAll('li').length===3 && /Prat/i.test(history[1].text) && /Alegre/i.test(history[1].text) && /bahía/i.test(history[1].text)","tres escenas de Valparaíso");
            if((await JS("info.reason==='limit'"))=="true") {
                await Ensure("!!feed.querySelector('button.resume')","opción de continuar");
                await JS("feed.querySelector('button.resume').click()");
                await Until("!!active && info.generated>=2",80);
                await JS("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))");
                await Until("!active",10);
                await Ensure("history.length===4","continuación y tecla Esc");
            }
            await JS("$('new').click();$('clear').click()");
            await Until("history.length===0 && feed.hidden && !cancelling",8);
        }
        Checkpoint("FIN");Close();
    }
    async Task RunChecks(){
        testDir=Path.Combine(home,"pruebas");
        try{
            Checkpoint("Inicio "+DateTime.Now.ToString("s"));
            await Until("document.getElementById('status') && typeof ready!='undefined' && ready",18);
            int w=(int)(1200*ScaleDpi()/96.0);
            int h=(int)(780*ScaleDpi()/96.0);
            ClientSize=new Size(w,h);
            if(cards){await RunExamples();return;}
            await Snap("Inicio");
            await Ensure("ready && !loaded && $('send').disabled && !active","preflight sin cargar el modelo");
            await Ensure("scroller.scrollWidth<=scroller.clientWidth && scroller.scrollHeight<=scroller.clientHeight+1","inicio de escritorio");
#if BMLX_SSD
            await JS("$('compare').click()");
            if(worker!=null)throw new Exception("Se abrió el motor al consultar resultados.");
            await Ensure("$('bench').open && document.querySelectorAll('#bench tbody tr').length===3 && !loaded && !active","comparación guardada sin abrir el motor");
            await Snap("Comparacion");
            await JS("document.querySelector('#bench .switcher button:last-child').click()");
            await Ensure("document.querySelector('#bench .switcher button:last-child').getAttribute('aria-pressed')==='true' && document.querySelector('#bench .highlight td').textContent===fmt(bankResults.find(r=>!r.newProcess && r.variant==='banco').rate,2)","medianas de segunda consulta");
            await Snap("Repeticion");
            await JS("$('bench').close()");
#endif
            ClientSize=new Size((int)(800*ScaleDpi()/96.0),(int)(584*ScaleDpi()/96.0));
            await Snap("Compacta");
            await Ensure("document.body.classList.contains('fold') && scroller.scrollWidth<=scroller.clientWidth && scroller.scrollHeight<=scroller.clientHeight+1","inicio compacto sin desborde");
            await JS("$('panelButton').click()");
            await Task.Delay(180);
            await Ensure("panel.clientWidth>0 && document.querySelector('main').inert","panel compacto");
            await JS("$('closePanel').click()");
            ClientSize=new Size(w,h);
            await Task.Delay(250);
            await Ensure("!document.querySelector('main').inert && !document.body.classList.contains('fold')","panel de escritorio");
            await Ensure("(()=>{let t=document.createElement('div');render(t,'**prueba** <img src=x onerror=alert(1)>\\n\x60\x60\x60python\\nprint(42)\\n\x60\x60\x60');return !t.querySelector('img') && t.querySelector('strong') && t.querySelector('pre code').textContent==='print(42)'})()","Markdown y HTML inerte");
            await Ensure("(()=>{let t=document.createElement('div');render(t,'**\u0060dato\u0060**\\n\\n|a|b|\\n|---|---|\\n|<h1>|2|');return !t.querySelector('h1') && t.querySelector('strong code').textContent==='dato' && t.querySelectorAll('td').length===2})()","tablas y código en negrita");
            if(Array.IndexOf(Environment.GetCommandLineArgs(),"--layout")>=0){Checkpoint("FIN");Close();return;}
            await JS("document.querySelector('[data-prompt]').click()");
            await Until("active && loaded",30);
            await Snap("Cargando");
            await Until("!active",150);
            await Ensure("history.length===2 && info.avxRows>0 && info.experts*3072===info.avxRows && info.generated>2 && info.rate>0","ejemplo generado por BMLX");
#if BMLX_SSD
            await Ensure("info.bank.files===80 && info.bank.seen>0 && info.bank.tileVisits===(info.experts-info.pairs)*56 && info.bank.recordVisits===(info.experts-info.pairs)*93","banco de expertos y bloques físicos de 32 KiB");
            await Ensure("$('status').textContent==='Activo' && panel.scrollHeight<=panel.clientHeight+1","estado de motor activo y panel visible");
            string manifest=await JS("info.bank.manifest");
            int firstPid=worker.Id;
#endif
            Checkpoint(await JS("JSON.stringify({reply:history[1].text,info})"));
            await Snap("Respuesta");
            await JS("$('details').click()");
            await Ensure("$('info').open && $('facts').innerText.includes('AVX2')","detalles de ejecución");
#if BMLX_SSD
            await Ensure("$('facts').innerText.includes(info.bank.manifest.slice(0,12)) && $('bankSeen').innerText.includes(fmt(info.bank.seen))","identidad del banco y expertos comprobados");
#endif
            await Snap("Detalles");
            await JS("$('info').close()");
            await Until("!loaded",IdleSeconds+10);
            Checkpoint("Espera automática "+IdleSeconds+" s (medidos "+activity.Elapsed.TotalSeconds.ToString("F1")+" s)");
            if(activity.Elapsed.TotalSeconds<IdleSeconds-0.2)throw new Exception("Liberación antes del tiempo configurado");
            await Ensure("history.length===2 && $('release').disabled && $('ram').textContent==='—'","descarga por inactividad sin borrar chat");
            await JS("$('new').click();$('confirm').querySelector('[data-close]').click()");
            await Ensure("history.length===2","cancelar chat nuevo");
            await JS("$('new').click();$('clear').click()");
            await Until("history.length===0 && feed.hidden",8);
            await JS("$('max').value=64;field.value='Dame una lista de los primeros 50 números primos.';field.dispatchEvent(new Event('input'));field.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',shiftKey:true,bubbles:true}))");
            await Ensure("!active && field.value.length>1","Mayús + Enter no envía");
            await JS("field.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))");
            await Until("!!active && $('max').disabled && $('stop').hidden===false",8);
            Checkpoint("OK envío con Enter y bloqueo de doble envío");
            await Until("active && info.generated>=2",65);
            int pid=worker.Id;
            await JS("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))");
            await Until("!active && !loaded",8);
            await Task.Delay(500);
            bool gone=false;
            try{using(var child=Process.GetProcessById(pid)){gone=child.HasExited;}}
            catch(ArgumentException){gone=true;}
            if(!gone)throw new Exception("Motor activo tras detener");
            await Ensure("feed.innerText.includes('interrumpida') && !$('send').hidden","detención durante generación");
            await Ensure("!!feed.querySelector('.resume')","opción de continuar tras interrumpir");
            await JS("document.dispatchEvent(new KeyboardEvent('keydown',{key:'n',ctrlKey:true,bubbles:true}))");
            await Ensure("$('confirm').open","Ctrl + N solicita confirmación");
            await JS("$('clear').click();$('max').value=128");
            await Until("history.length===0 && feed.hidden",8);
            await Ask("¿Cuál es la capital de Chile? Solo el nombre.");
            await Until("!active",70);
            await Ensure("history[1].text.includes('Santiago')","reinicio del motor");
#if BMLX_SSD
            if(worker.Id==firstPid || (await JS("info.bank.manifest"))!=manifest)
                throw new Exception("No se pudo confirmar la reutilización del banco.");
            Checkpoint("OK banco persistente en procesos distintos "+manifest);
#endif
            await JS("$('release').click()");
            await Until("!loaded && $('release').disabled",2);
            await Ask("¿Y en qué continente se encuentra? Responde en una frase.");
            await Until("!active",90);
            await Ensure("history.length===4 && /[Aa]m[ée]rica|[Ss]udam[ée]rica/.test(history[3].text) && info.reused===0","historial conservado tras liberar");
            Checkpoint(await JS("JSON.stringify({reply:history[3].text,info})"));
            await Snap("Conversacion");
            await JS("$('new').click();$('clear').click()");
            await Until("!loaded && !history.length",8);
            await Ask("¿Qué es la caché L1?");
            await Until("active && loaded",30);
            await JS("$('stop').click()");
            await Until("!active && !loaded",8);
            await Ensure("field.value==='¿Qué es la caché L1?' && !history.length","cancelar antes del primer token recupera el texto");
            await Ask("😀 " + new String('語',4200));
            await Until("!active",45);
            await Ensure("!$('notice').hidden && $('notice').innerText.includes('2048') && field.value.includes('😀') && !history.length","mensaje largo conservado al rechazarlo");
            await Ask("¿Cuánto es 8 × 7? Responde solo con el número.");
            await Until("!active",70);
            await Ensure("history.length===2 && history[1].text.includes('56') && $('notice').hidden","recuperación tras el error de contexto");
            await Ask("Enumera los números del uno al treinta en palabras.");
            await Until("active && info.generated>=2",65);
            Checkpoint("Cierre con el motor en generación. PID "+worker.Id);
            Checkpoint("FIN");
            Close();
        }catch(Exception e){
            Checkpoint("FALLO "+e.ToString());
            Fatal(e.ToString());
        }
    }
}
