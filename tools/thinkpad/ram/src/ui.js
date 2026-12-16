'use strict';
const $=s=>document.getElementById(s);
const bridge=window.chrome.webview;
const post=msg=>bridge.postMessage(msg);
const make=(tag,cls,text)=>{
  const n=document.createElement(tag);
  if(cls)n.className=cls;
  if(text!==undefined)n.textContent=text;
  return n;
};
function icon(name){
  const ns='http://www.w3.org/2000/svg',v=document.createElementNS(ns,'svg'),use=document.createElementNS(ns,'use');
  use.setAttribute('href','#i-'+name);v.append(use);v.setAttribute('aria-hidden','true');return v;
}
function button(label,img,click){
  const b=make('button');b.type='button';b.append(icon(img),label);b.onclick=click;return b;
}
// A still, depth-sorted ribbon drawn entirely on this device.
function emblem(){
  const cv=$('knot'),ctx=cv.getContext('2d'),N=580,M=32,tau=Math.PI*2;
  const sin=Math.sin,cos=Math.cos;
  const curve=u=>{
    const x=sin(u)+2*sin(2*u),y=cos(u)-2*cos(2*u),z=-1.14*sin(3*u);
    return [x*.99-y*.12,.89*(y*.99+x*.12)+.39*z,.89*z-.39*y];
  };
  const unit=a=>a.map(x=>x/Math.hypot(...a));
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const strips=[];
  let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
  for(let i=0;i<=N;i++){
    const u=i*tau/N,c=curve(u),f=curve(u+.001),t=unit(f.map((x,j)=>x-c[j]));
    const n=unit(cross(t,[0,0,1])),b=cross(t,n);
    let points=[];
    for(let j=0;j<=M;j++){
      const theta=u*2+.52*sin(3*u)+.3;
      const v=(j/M-.5)*2;
      const w=.53*v,h=.19*(v*v-.5);
      const p=c.map((x,k)=>x+n[k]*(w*cos(theta)-h*sin(theta))+b[k]*(w*sin(theta)+h*cos(theta)));
      x0=Math.min(x0,p[0]);x1=Math.max(x1,p[0]);y0=Math.min(y0,p[1]);y1=Math.max(y1,p[1]);
      points.push(p);
    }
    if(i)strips.push({a:last,b:points,z:c[2],u:u});
    var last=points;
  }
  const px=([x,y])=>[cv.width/2+((x-(x1+x0)/2)/(x1-x0))*cv.height*1.14,
                   cv.height/2-((y-(y1+y0)/2)/(y1-y0))*cv.height*.95];
  const grad=ctx.createRadialGradient(435,249,0,435,249,245);
  grad.addColorStop(0,'#5ccddb22');grad.addColorStop(1,'#559cdd00');
  ctx.fillStyle=grad;ctx.fillRect(0,0,870,498);
  ctx.lineCap='round';
  for(const part of strips.sort((a,b)=>a.z-b.z)){
    const a=part.a.map(px),b=part.b.map(px);
    ctx.beginPath();a.forEach(p=>ctx.lineTo(...p));[...b].reverse().forEach(p=>ctx.lineTo(...p));ctx.closePath();
    ctx.fillStyle='#0c1e28';ctx.fill();ctx.lineWidth=.7;ctx.strokeStyle='#132b35';ctx.stroke();
    for(let j=0;j<=M;j++){
      const k=j/M,u=part.u,z=part.z;
      const edge=j==0||j==M,glint=Math.pow(.5+.5*cos(4*u+3*k+1.4),2);
      const lum=Math.min(1,.50+.17*z+.28*glint+(edge?.32:0));
      const mix=.5+.5*sin(2*u+.7+k*1.8);
      ctx.strokeStyle='rgb('+Math.floor((66+mix*75)*lum)+','+Math.floor((249-mix*80)*lum)+','+Math.floor((215+mix*51)*lum)+')';
      ctx.lineWidth=edge?3.1:1.48;
      ctx.beginPath();ctx.moveTo(...a[j]);ctx.lineTo(...b[j]);ctx.stroke();
    }
  }
}
emblem();

// Render only supported Markdown structures. Input and output are never HTML.
function inline(node,s){
  let i=0;
  const re=/\x60([^\x60\n]+)\x60|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*/g;
  for(const m of s.matchAll(re)){
    node.append(s.slice(i,m.index));
    if(m[1])node.append(make('code','',m[1]));
    else node.append(inline(make(m[2]?'strong':'em'),m[2]||m[3]));
    i=m.index+m[0].length;
  }
  node.append(s.slice(i));return node;
}
function render(node,source){
  const text=source.replace(/\r\n?/g,'\n'),lines=text.split('\n'),fragment=document.createDocumentFragment();
  const fence=/^\s*\x60{3}(.*)$/,list=/^\s*([-+*]|\d+[.)])\s+(.+)/,head=/^#{1,5}\s+(.+)/;
  const cells=s=>s.trim().replace(/^\||\|$/g,'').split('|').map(x=>x.trim());
  const table=i=>lines[i]?.includes('|') && lines[i+1]?.includes('|') && cells(lines[i+1]).every(c=>/^:?-{3,}:?$/.test(c));
  const normal=i=>lines[i]?.trim() && !fence.test(lines[i]) && !list.test(lines[i]) &&
                         !head.test(lines[i]) && !/^>\s/.test(lines[i]) && !table(i);
  for(let i=0;i<lines.length;){
    const line=lines[i];let m;
    if(!line.trim()){i++;continue;}
    if((m=line.match(fence))){
      i++;
      const body=[];
      while(i<lines.length && !fence.test(lines[i]))body.push(lines[i++]);
      i++;
      const wrap=make('div','codeblock'),bar=make('div','codehead'),pre=make('pre'),code=body.join('\n');
      bar.append(make('span','',m[1].trim().slice(0,30)||'Código'),button('Copiar','copy',()=>copy(code)));
      pre.append(make('code','',code));wrap.append(bar,pre);fragment.append(wrap);
    }else if(table(i)){
      const wrap=make('div','tablebox'),t=make('table');
      const row=(s,kind)=>{const r=make('tr');cells(s).forEach(c=>r.append(inline(make(kind),c)));t.append(r);};
      row(lines[i],'th');i+=2;
      while(i<lines.length && lines[i].includes('|'))row(lines[i++],'td');
      wrap.append(t);fragment.append(wrap);
    }else if((m=line.match(head))){
      fragment.append(inline(make(line.startsWith('###')?'h4':'h3'),m[1]));i++;
    }else if((m=line.match(list))){
      const num=/^\d/.test(m[1]),ul=make(num?'ol':'ul');if(num)ul.start=parseInt(m[1],10);
      while(i<lines.length && (m=lines[i].match(list)) && num===/^\d/.test(m[1])){
        ul.append(inline(make('li'),m[2]));i++;
      }
      fragment.append(ul);
    }else if(/^>\s/.test(line)){fragment.append(inline(make('blockquote'),line.slice(2)));i++;}
    else{
      const p=[line];i++;
      while(i<lines.length && normal(i))p.push(lines[i++]);
      fragment.append(inline(make('p'),p.join('\n')));
    }
  }
  node.replaceChildren(fragment);
}
const field=$('prompt'),scroller=$('scroller'),feed=$('feed'),panel=$('panel');
let history=[],active=null,loaded=false,cancelling=false,pin=true,ready=false;
const models={
  '4B':{name:'Qwen3.5 4B',size:'2,59 GB',format:'Q4_K_S',kernel:'AVX2'},
  '9B':{name:'Qwen3.5 9B',size:'5,39 GB',format:'Q4_K_S',kernel:'AVX2'},
  '27B':{name:'Bonsai 2.5 27B',size:'7,67 GB',format:'Q2_0',kernel:'GGML'}
};
const engineNames={bmlx:'BMLX',llama:'llama.cpp',native:'llama.cpp nativo'};
const tabs=Array.from(document.querySelectorAll('[data-engine]'));
let current='4B',engine='bmlx',pendingChange=null;
function setModel(id){
  current=id;
  const m=models[id];
  const raw=engine==='bmlx';
  tabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.engine===engine)));
  $('choose').value=id;
  $('weight').textContent=m.size+' en disco';
  $('cpu').textContent='CPU · 4 hilos · '+m.format;
  $('blockName').textContent=raw?'Bloque L1':'Compilación';
  $('blockValue').textContent=raw?'32 KiB':engine==='llama'?'AVX2':'Nativa';
  $('kernel').textContent=raw?m.kernel:'GGML';
  $('rowTitle').textContent=raw?'Filas '+m.kernel:engine==='llama'?'Tensores del modelo':'Tensores reordenados';
  $('rowTitle').title=raw?'Filas de proyecciones densas':engine==='llama'?'Tensores cargados desde el GGUF':'Tensores en el búfer CPU_REPACK de llama.cpp';
  $('factsModel').textContent=m.name+' · '+m.format+' · '+engineNames[engine];
  $('factNote').textContent='La velocidad excluye el primer token. Windows verifica todas las páginas de pesos. Las lecturas se miden después de cargar el modelo. '+
     (engine==='native'?'llama.cpp usa su configuración nativa de CPU y reordena los pesos compatibles.':engine==='llama'?'Se usa el grafo estándar de llama.cpp en la misma compilación AVX2 de BMLX.':id==='27B'?'Bonsai usa el producto Q2_0 de GGML con bloques de BMLX.':'BMLX usa AVX2 para Q4_K y conserva GGML en las cuatro matrices Q5_K.');
}
setModel(current);
function changeTarget(id,backend,compare=null){
  if(active||cancelling||(!compare&&id===current&&backend===engine))return;
  pendingChange={id,backend,compare};
  release('switch');
}
tabs.forEach(b=>b.onclick=()=>changeTarget(current,b.dataset.engine));
$('choose').onchange=()=>{
  const id=$('choose').value;
  if(cancelling||active||!Object.hasOwn(models,id)){$('choose').value=current;return;}
  changeTarget(id,engine);
};
let info={},arrivals=[],speeds=[],toastTimer,progressTimer,lastStage='';
const fmt=(v,d=0)=>v.toLocaleString('es-CL',{minimumFractionDigits:d,maximumFractionDigits:d});
const size=v=>v?fmt(v/(1024**3),2)+' GiB':'—';
const seconds=v=>v?fmt(v/1000,2)+' s':'—';
const status=(s,cls='online')=>{$('status').textContent=s;$('status').className='badge '+cls;};
const say=s=>{$('live').textContent=s;};
function toast(s){
  $('toast').textContent=s;$('toast').hidden=false;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>{$('toast').hidden=true;},2400);
}
function notice(s){
  $('notice').hidden=!s;$('notice').firstElementChild.textContent=s||'';
}
$('notice').querySelector('button').onclick=()=>notice('');
function copy(s){if(s)post({op:'copy',text:s});}
function controls(){
  const busy=!!active;
  $('send').hidden=busy;
  $('send').disabled=busy||cancelling||!field.value.trim();
  $('stop').hidden=!busy;
  $('stop').disabled=cancelling;
  $('max').disabled=busy||cancelling;$('release').disabled=busy||cancelling||!loaded;
  $('new').disabled=cancelling;
  $('choose').disabled=busy||cancelling;
  tabs.forEach(b=>b.disabled=busy||cancelling);
  const compare=feed.querySelector('.entry:last-child button.compare');
  if(compare)compare.disabled=busy||cancelling;
  $('count').hidden=field.value.length<3900;
  $('count').textContent=field.value.length+' / 4500';
  document.querySelector('.keyhint').hidden=busy||field.value.length>=3900;
  field.placeholder=busy?'Puedes escribir tu próxima pregunta…':'Escribe un mensaje a '+models[current].name+'…';
}
function resize(){
  field.style.height='auto';field.style.height=field.scrollHeight+'px';controls();
}
function down(){
  if(pin)scroller.scrollTop=scroller.scrollHeight;
  $('jump').hidden=pin||feed.hidden;
}
function bottom(){pin=true;down();}
scroller.onscroll=()=>{
  pin=scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<44;
  $('jump').hidden=pin||feed.hidden;
};
$('jump').onclick=bottom;
field.oninput=()=>{resize();down();};
field.onkeydown=e=>{
  if(e.key==='Enter' && !e.shiftKey && !e.isComposing){
    e.preventDefault();if(!active)submit(field.value);
  }
};
$('composer').onsubmit=e=>{e.preventDefault();submit(field.value);};
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>submit(b.dataset.prompt,true));
function graph(){
  const values=speeds.slice(-32);
  if(values.length<1){
    $('line').setAttribute('d','M0 60H248');$('line').setAttribute('stroke','#5d6757');
    $('spot').setAttribute('visibility','hidden');$('area').removeAttribute('d');return;
  }
  const cap=Math.max(4,...values)*1.07,points=values.map((y,i)=>[3+242*i/Math.max(values.length-1,1),60-56*y/cap]);
  const path='M'+points.map(p=>p.join(' ')).join('L');
  $('line').setAttribute('d',path);$('line').setAttribute('stroke','#77e7e5');
  $('area').setAttribute('d',path+'L'+points.at(-1)[0]+' 60L3 60Z');
  $('spot').setAttribute('visibility','visible');$('spot').setAttribute('cx',points.at(-1)[0]);$('spot').setAttribute('cy',points.at(-1)[1]);
}
function metrics(e={}){
  Object.assign(info,e);delete info.text;
  if(e.event==='token'){
    arrivals.push(e.elapsed);
    if(arrivals.length>5)arrivals.shift();
    if(arrivals.length>1){
      const span=arrivals.at(-1)-arrivals[0];
      if(span>0)speeds.push(1000*(arrivals.length-1)/span);
    }
  }
  const used=(info.input||info.total||0)+(info.generated||0);
  $('rate').textContent=info.rate?fmt(info.rate,2):'—';
  $('first').textContent=seconds(info.first);
  $('tokens').textContent=fmt(info.generated||0);
  $('ram').textContent=loaded?size(info.ram):'—';
  const counted=current==='27B'?info.ggmlRows:info.avxRows;
  const tensors=engine==='llama'?info.fileTensors:info.repacked;
  $('rows').textContent=engine!=='bmlx'?(tensors!=null?fmt(tensors):'—'):counted?fmt(counted/1e6,1)+' M':'—';
  $('rows').classList.toggle('measured',engine!=='bmlx'?tensors!=null:!!counted);
  const complete=!!(loaded && info.pages && info.pages===info.pinnedPages);
  $('resident').textContent=complete?'100 %':'—';
  $('resident').classList.toggle('measured',complete);
  $('resident').title=complete?fmt(info.pinnedPages)+' páginas de 4 KiB fijadas por Windows':'Se verifica al cargar el modelo';
  $('used').textContent=used+' / 2048';
  $('fill').style.width=Math.min(100,100*used/2048)+'%';
  $('memoryNote').hidden=!info.omitted;
  $('memoryNote').textContent=info.omitted?'Turnos antiguos fuera del contexto: '+info.omitted:'';
  graph();
  if($('info').open)facts();
}
function facts(){
  $('facts').replaceChildren();
  const data=[
    ['Perfil',engine==='native'?'CPU nativa · GGML':engine==='llama'?'CPU AVX2 · GGML':'L1 32 KiB · '+models[current].kernel],
    ['Carga inicial',seconds(info.loadMs)],
    ['Tensores del modelo',info.fileTensors?fmt(info.fileTensors):'—'],
    ['Pesos en RAM',loaded?size(info.weightBytes):'—'],
    ['Páginas fijadas',loaded&&info.pages?fmt(info.pinnedPages)+' / '+fmt(info.pages):'—'],
    ['Lecturas durante el turno',info.readBytes==null?'—':fmt(info.readBytes)+' B'],
    ['Entrada',fmt(info.input||info.total||0)+' tokens'],
    ['Contexto reutilizado',fmt(info.reused||0)+' tokens'],
    ['Generados',fmt(info.generated||0)+' tokens'],
    ['Tiempo del motor',seconds(info.elapsed)],
    ...(engine!=='bmlx'?[['Tensores reordenados',info.repacked!=null?fmt(info.repacked):'—']]:[
       ['Proyecciones densas',fmt(info.projections||0)],
       ['Filas BMLX AVX2',fmt(info.avxRows||0)],
       ['Filas GGML',fmt(info.ggmlRows||0)]]),
    ['RAM disponible al medir',size(info.available)]
  ];
  for(const [name,value] of data){const row=make('div');row.append(make('dt','',name),make('dd','',value));$('facts').append(row);}
}
function stage(s){
  if(!active||active.text)return;
  if(lastStage!==s){say(s);lastStage=s;}
  active.wait.textContent=s+' · '+fmt((performance.now()-active.start)/1000,0)+' s';
}
function submit(text,keepDraft=false,original=null){
  text=text.trim();
  if(!text||active||cancelling)return;
  notice('');$('home').hidden=true;feed.hidden=false;
  const item=original?original.item:make('section','entry');
  const assistant=make('div',original?'assistant other':'assistant');
  const author=make('div','author');author.append(icon('brand'),models[current].name,make('span','engineTag '+engine,engineNames[engine]));
  const answer=make('div','answer'),wait=make('span','thinking'),tools=make('div','tools');
  answer.append(wait);assistant.append(author,answer,tools);
  if(original)item.classList.add('reviewing');
  else {item.append(make('div','user',text));feed.append(item);}
  item.append(assistant);
  const before=original?history.slice(0,-2):history;
  const keep=before.slice(-128);
  const maximum=original?original.maximum:Number($('max').value);
  active={item,question:text,answer,wait,tools,assistant,text:'',start:performance.now(),oldTurns:Math.max(0,(before.length-keep.length)/2),
          original,maximum,model:current,engine,wasLoaded:loaded};
  info=loaded?{limit:info.limit,ram:info.ram,loadMs:info.loadMs,weightBytes:info.weightBytes,
    fileTensors:info.fileTensors,pages:info.pages,pinnedPages:info.pinnedPages,repacked:info.repacked}:{};
  speeds=[];arrivals=[];metrics();
  if(!keepDraft)field.value='';
  resize();bottom();
  lastStage='';stage(loaded?'Preparando la respuesta':'Abriendo '+models[current].name);
  progressTimer=setInterval(()=>{if(active&&!active.text)stage(lastStage);},500);
  status(loaded?'Procesando':'Cargando','waiting');
  post({op:'generate',engine,model:current,messages:[...keep,{role:'user',text}],max:maximum});
}
function stop(){
  if(!active||cancelling)return;
  cancelling=true;controls();status('Deteniendo','waiting');post({op:'stop'});
}
$('stop').onclick=stop;
function appendText(s){
  if(!active||!s)return;
  active.text+=s;
  if(active.text.trim()){
    active.answer.classList.add('streaming');
    render(active.answer,active.text);down();
  }
}
function comparison(turn){
  const box=make('div','comparison'),t=make('table');
  const row=(tag,cls,values)=>{
    const tr=make('tr',cls);for(const x of values)tr.append(make(tag,'',x));t.append(tr);
  };
  row('th','',['Motor','Tokens','Tokens/s','1.er token','Carga','Total','RAM']);
  for(const r of [turn.original,turn]){
    const v=r.stats;
    row('td',r.engine,[engineNames[r.engine],fmt(v.generated),v.rate?fmt(v.rate,2):'—',
      seconds(v.first),r.wasLoaded?'En RAM':seconds(v.loadMs),seconds(v.totalMs||v.elapsed),size(v.ram)]);
  }
  const short=[turn.original,turn].some(r=>r.stats.generated<10);
  const context=[turn.original,turn].some(r=>r.stats.reused>0);
  const notes=['El primer token y el total incluyen la carga si la hubo.'];
  if(short)notes.push('Con tan pocos tokens la velocidad puede variar mucho.');
  if(context)notes.push('La primera respuesta reutilizó parte del contexto.');
  notes.push('El chat sigue con la respuesta de '+engineNames[turn.engine]+'.');
  box.append(t,make('p','',notes.join(' ')));
  turn.item.append(box);
}
function finish(why){
  if(!active)return;
  const turn=active;
  clearInterval(progressTimer);cancelling=false;
  turn.answer.classList.remove('streaming');
  if(turn.original){
    turn.item.classList.remove('reviewing');
    if(!turn.text.trim()||why==='stop'||why==='error'){
      turn.assistant.remove();active=null;
      if(why==='stop')toast('Comparación cancelada. Se conserva la respuesta anterior.');
      resize();down();field.focus();return;
    }
  }
  if(turn.text.trim()){
    turn.stats={...info};
    if(turn.original){
      history[history.length-1]={role:'assistant',text:turn.text};
      turn.item.classList.add('compared');
      comparison(turn);
    }else history.push({role:'user',text:turn.question},{role:'assistant',text:turn.text});
    render(turn.answer,turn.text);
    turn.tools.append(button('Copiar','copy',()=>copy(turn.text)));
    if(info.generated)turn.tools.append(make('span','',fmt(info.generated)+(info.generated===1?' token':' tokens')+(info.rate?' · '+fmt(info.rate,2)+' tokens/s':'')));
    if(why==='limit')turn.tools.append(make('span','','Límite alcanzado'));
    if(why==='stop'||why==='error')turn.tools.append(make('span','','Respuesta interrumpida'));
    if(why==='limit'||why==='stop'){
      const resume=button('Continuar','retry',()=>submit('Continúa la respuesta anterior desde donde quedaste, sin repetir lo que ya escribiste.',true));
      resume.className='resume';turn.tools.append(resume);
    }
    if(!turn.original&&(why==='end'||why==='limit')){
      const other=turn.engine==='bmlx'?'llama':'bmlx';
      const b=button('Comparar con '+engineNames[other],'compare',()=>{
        if(turn.item===feed.lastElementChild&&!turn.item.classList.contains('compared'))changeTarget(turn.model,other,turn);
      });
      b.className='compare';b.title='Repetir la pregunta con el mismo modelo, historial y límite de tokens';turn.tools.append(b);
    }
    say('Respuesta lista. '+(info.generated||0)+' tokens.');
  }else{
    turn.item.remove();
    feed.hidden=!feed.children.length;$('home').hidden=!feed.hidden;
    if(!field.value)field.value=turn.question;
    if(why==='stop')toast('Generación detenida');
  }
  active=null;resize();down();field.focus();
}
function onMessage(e){
  const d=e.data;
  if(cancelling && d.event!=='released' && d.event!=='error')return;
  switch(d.event){
    case 'ready':
      ready=true;if(!active)status('Listo');break;
    case 'loading':
      status('Cargando','waiting');stage('Cargando '+models[current].size+' en RAM');metrics(d);break;
    case 'loaded':
      loaded=true;stage('Pesos verificados en RAM');metrics(d);controls();break;
    case 'prefill':
      if(!active)break;
      d.omitted+=active.oldTurns;
      status('Procesando','waiting');metrics(d);
      stage(d.processed===d.total?'Preparando la respuesta':'Leyendo el mensaje · '+d.processed+' de '+d.total+' tokens');
      break;
    case 'token':
      if(!active)break;
      status('Generando');metrics(d);appendText(d.text);break;
    case 'done':
      if(!active)break;
      metrics(d);appendText(d.text);finish(d.reason);status('En memoria');controls();break;
    case 'released':
      loaded=false;cancelling=false;status('Listo');
      if(d.reason==='stop')finish('stop');
      if(d.reason==='idle')toast('RAM liberada por inactividad');
      if(d.reason==='pressure')toast('Se liberó la RAM por falta de memoria. El chat se conserva.');
      if(d.reason==='release')toast('RAM liberada. Se conserva el chat.');
      if(d.reason==='switch'&&pendingChange){
        const target=pendingChange;pendingChange=null;engine=target.backend;
        setModel(target.id);info={};speeds=[];arrivals=[];notice('');
        if(target.compare){submit(target.compare.question,true,target.compare);return;}
        toast(engineNames[engine]+' · '+models[current].name+(history.length?' · Se conserva el chat':' · Se cargará al enviar'));
        field.focus();
      }
      if(d.reason==='reset')resetUI();
      metrics();controls();break;
    case 'error':
      loaded=false;cancelling=false;pendingChange=null;$('choose').value=current;status('Revisar','error');
      finish('error');notice(d.message);metrics();controls();break;
    case 'copied':toast('Copiado al portapapeles');break;
    case 'copyError':toast('No se pudo copiar. Selecciona el texto y usa Ctrl + C.');break;
  }
}
bridge.addEventListener('message',onMessage);
// Historical measurements only. No worker is launched to display this dialog.
const observations=JSON.parse($('observaciones').textContent);
const measures=Array.from($('measures').querySelectorAll('button'));
let measure=0;
const benchNotes={
  igual:'Mismos pesos y tokens. Solo cambia el operador de las capas densas. Bonsai usa GGML con bloques de BMLX. En otra serie de 4B se invirtió el orden en tokens/s. llama.cpp empezó antes en los ocho pares de 4B.',
  operador:'Ambos usan la misma compilación nativa y el mismo formato de pesos. Se activa o desactiva el operador BMLX.',
  aplicacion:'Se compara BMLX en AVX2 con llama.cpp original compilado para esta CPU. Cambian también OpenMP y la reorganización de pesos compatibles. La diferencia incluye esos efectos.',
  tarjetas:'Se repitieron dos veces las tres preguntas de inicio. Ambos motores usaron el mismo binario AVX2 y la misma continuación en cada par.',
  ssd:'Los 32,90 GB de Qwen 4 se leen mediante archivos mapeados en el SSD. El límite del motor fue de 7,5 GiB. La caché de archivos puede influir en el resultado.'
};
function renderBench(){
  const suite=$('suite').value;
  const series=observations[suite],ref=suite==='aplicacion'?'native':'llama';
  const high=Math.max(...Object.values(series).flatMap(rows=>rows.map(v=>v[measure])));
  const speed=measure===0;
  measures.forEach((v,i)=>v.setAttribute('aria-pressed',String(i===measure)));
  const summary=suite==='tarjetas'?
    ['Velocidad conjunta de seis respuestas','Mediana de seis respuestas','Tiempo medio por respuesta'][measure]:
    'Mediana de cuatro respuestas de 48 tokens';
  $('benchIntro').textContent=summary+' · '+(speed?'Más es mejor':'Menos es mejor');
  const bars=$('bars');bars.replaceChildren();
  for(const [model,rows] of Object.entries(series)){
    const group=make('section','benchGroup'),title=make('div','benchHead');
    const a=rows[0][measure],b=rows[1][measure];
    // Values in the embedded table have up to five decimal places.
    // Subtract their integer units so a half-centisecond stays exact.
    const diff=speed?100*(a/b-1):(Math.round(a*1e5)-Math.round(b*1e5))/1e5;
    const sign=diff<0?'−':diff>0?'+':'';
    const delta=sign+fmt(Math.abs(diff),speed?1:2)+(speed?' %':' s');
    title.append(make('strong','',models[model]?.name||'Qwen 4 35B-A3B'),make('span','','BMLX  '+delta));
    group.append(title);
    for(const [kind,value] of [['bmlx',a],[ref,b]]){
      const line=make('div','benchLine '+kind),track=make('div','track'),bar=make('div');
      bar.style.width=(value/high*100)+'%';
      track.append(bar);track.setAttribute('aria-hidden','true');
      line.append(make('span','',engineNames[kind]),track,make('b','',fmt(value,2)+(speed?' t/s':' s')));
      group.append(line);
    }
    bars.append(group);
  }
  $('benchFoot').textContent=benchNotes[suite]+' El cambio de BMLX se calcula respecto a '+engineNames[ref]+'. Se excluye la carga del modelo.';
}
$('results').onclick=()=>{renderBench();$('bench').showModal();$('bench').scrollTop=0;};
$('suite').onchange=renderBench;
measures.forEach((button,i)=>button.onclick=()=>{measure=i;renderBench();});
$('details').onclick=()=>{facts();$('info').showModal();};
function release(op){
  if(cancelling)return;
  cancelling=true;controls();status('Liberando','waiting');post({op});
}
$('release').onclick=()=>{if(!active && loaded)release('release');};
function resetUI(){
  history=[];active=null;clearInterval(progressTimer);feed.replaceChildren();$('home').hidden=false;feed.hidden=true;
  info={};arrivals=[];speeds=[];notice('');field.value='';resize();field.focus();pin=true;scroller.scrollTop=0;$('jump').hidden=true;
}
$('new').onclick=()=>{
  if(active||history.length||field.value.trim())$('confirm').showModal();
  else field.focus();
};
$('clear').onclick=()=>{$('confirm').close();release('reset');};
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close());
const compact=matchMedia('(max-width:880px)');
function fold(hide){
  document.body.classList.toggle('fold',hide);$('panelButton').setAttribute('aria-expanded',String(!hide));
  document.querySelector('main').inert=!hide&&compact.matches;
  if(!hide&&compact.matches)$('closePanel').focus();else field.focus();
  requestAnimationFrame(down);
}
fold(compact.matches);
$('panelButton').onclick=()=>fold(!document.body.classList.contains('fold'));
$('shade').onclick=$('closePanel').onclick=()=>fold(true);
compact.onchange=()=>fold(compact.matches);
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]'))return;
  if(e.key==='Escape'){
    if(compact.matches&&!document.body.classList.contains('fold'))fold(true);
    else if(active)stop();
  }
  if(e.ctrlKey&&e.key.toLowerCase()==='n'){e.preventDefault();$('new').click();}
});
window.addEventListener('resize',()=>{resize();down();});
resize();post({op:'hello'});field.focus();
