// This resource is embedded only in the SSD build. Keep the last measured
// values visible after the process closes, with a separate open/closed state.
window.bankPanel=(()=>{
  document.title='Qwen 4 · Banco BMLX';
  document.body.classList.add('persistent');
  document.querySelector('.hero p').textContent='Qwen 4 usa los expertos BMLX guardados en el SSD de tu ThinkPad.';
  const chip=document.querySelector('.chip');
  chip.textContent='35B-A3B · SSD';
  const card=make('section','bankCard');
  card.setAttribute('aria-label','Banco de expertos en el SSD');
  const head=make('div','bankHeader');
  const state=make('span','bankState','En reposo');
  head.append(icon('layers'),make('strong','','Banco BMLX'),state);
  const line=make('div','bankLine');
  const seen=make('b','','—');
  seen.id='bankSeen';
  line.title='Expertos distintos que el proceso ha leído y comprobado desde que abrió el banco.';
  line.append(make('span','','Expertos leídos'),seen);
  const track=make('div','track'),bar=make('span');
  track.append(bar);track.setAttribute('aria-hidden','true');
  card.append(head,line,track);
  document.querySelector('.profile').append(card);
  const description=$('info').querySelector('p:last-child');
  description.textContent='El banco permanece en el SSD al liberar la RAM. Los expertos se cuentan una vez por proceso. Las visitas a bloques incluyen el mensaje y la respuesta. Los 32 KiB limitan los pesos y sus cabeceras por bloque. La L1 de datos física tiene 48 KiB.';
  let bank=null;
  function update(e){
    if(e.bank)bank=e.bank;
    if(!loaded && !history.length && !active)bank=null;
    const open=!!bank && loaded;
    state.classList.toggle('live',open);
    state.textContent=open?'Abierto':active?'Abriendo':bank?'Cerrado':'En reposo';
    seen.textContent=bank?fmt(bank.seen)+' / '+fmt(bank.experts):'—';
    bar.style.width=(bank?100*bank.seen/bank.experts:0)+'%';
    bar.classList.toggle('live',open);
  }
  function details(data){
    const label=bank?bank.manifest.slice(0,12):'—';
    data.splice(1,0,
      ['Manifiesto SHA-256',label],
      ['Archivos en el SSD',bank?fmt(bank.files)+' · '+size(bank.bytes):'—'],
      ['Apertura del banco',bank?fmt(bank.openMs,1)+' ms':'—'],
      ['Bloques guardados',bank?fmt(bank.tiles):'—'],
      ['Visitas a bloques',info.bank?fmt(info.bank.tileVisits):'—']);
  }
  return {update,details};
})();

// Historical measurements are separate from the live counters in the panel.
// Changing the view never launches a worker or interrupts a conversation.
(()=>{
  const labels={'banco':'BMLX · Banco SSD','bmlx':'BMLX · GGUF','llama.cpp':'llama.cpp · GGUF'};
  const dialog=make('dialog','comparison');
  dialog.id='bench';
  const title=make('h2','','Comparar motores');
  title.id='comparisonTitle';
  dialog.setAttribute('aria-labelledby',title.id);
  const head=make('div','modalhead');
  const close=button('','close',()=>dialog.close());
  close.className='square';close.setAttribute('aria-label','Cerrar comparación');
  head.append(title,close);
  const subtitle=make('p','machine','Qwen 4 35B-A3B · Core Ultra 5 226V · 4 hilos AVX2');
  const toggle=make('div','switcher');
  toggle.setAttribute('role','group');
  toggle.setAttribute('aria-label','Momento de la medición');
  const first=make('button','','Proceso nuevo'),next=make('button','','Segunda consulta');
  toggle.append(first,next);
  const description=make('p','condition');
  const table=make('table','scoreboard');
  table.setAttribute('aria-label','Medianas observadas en el ThinkPad');
  const header=table.createTHead().insertRow();
  for(const label of ['Motor','Tokens/s','Primer token','Total']){
    const c=make('th','',label);
    c.scope='col';header.append(c);
  }
  const body=table.createTBody();
  const span=make('p','range');
  const samples=make('p','samples');
  const scale=Math.max(...bankResults.map(r=>r.rateMax));
  const choose=newProcess=>{
    const rows=bankResults.filter(r=>r.newProcess===newProcess);
    first.setAttribute('aria-pressed',String(newProcess));
    next.setAttribute('aria-pressed',String(!newProcess));
    description.textContent=newProcess?
      'Primera pregunta al abrir el motor. Windows puede conservar páginas en caché.':
      'La misma pregunta con el motor abierto y el contexto de conversación vacío.';
    body.replaceChildren();
    for(const r of rows){
      const tr=body.insertRow();
      if(r.variant==='banco')tr.className='highlight';
      const label=make('th','',labels[r.variant]);
      label.scope='row';
      const bar=make('div','meter'),fill=make('span');
      bar.setAttribute('aria-hidden','true');
      fill.style.width=(100*r.rate/scale)+'%';bar.append(fill);label.append(bar);
      tr.append(label);
      for(const value of [fmt(r.rate,2),seconds(r.first),seconds(r.elapsed)])tr.insertCell().textContent=value;
      tr.title=fmt(r.rateMin,2)+' – '+fmt(r.rateMax,2)+' tokens/s';
    }
    const bank=rows.find(r=>r.variant==='banco');
    span.textContent='El banco BMLX registró entre '+fmt(bank.rateMin,2)+' y '+fmt(bank.rateMax,2)+' tokens/s.';
    samples.textContent='Medianas de '+fmt(bank.n)+' rondas guardadas en este ThinkPad. Los tres motores procesaron los mismos 65 tokens de entrada y 48 de salida. La velocidad excluye el primer token. El tiempo total lo incluye.';
  };
  first.onclick=()=>choose(true);
  next.onclick=()=>choose(false);
  dialog.append(head,subtitle,toggle,description,table,span,samples);
  document.body.append(dialog);
  const open=make('button','quiet');
  open.id='compare';
  open.title='Comparar motores';open.setAttribute('aria-label',open.title);
  open.append(icon('trend'),make('span','','Comparar'));
  open.onclick=()=>{choose(true);dialog.showModal();};
  $('new').before(open);
})();
