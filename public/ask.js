// The chat. The answer comes as one JSON object per line: what the model thinks, each step while it looks things up, and the text as it is written.
(() => {
  const ADDRESS=['localhost','127.0.0.1'].includes(location.hostname)?'http://localhost:8000':'https://ask.greendune-47fec9d4.swedencentral.azurecontainerapps.io';
  const $=id=>document.getElementById(id),make=(tag,text='',name='')=>{const item=document.createElement(tag);item.textContent=text;if(name)item.className=name;return item};
  const DOING={search_notes:'Searched the notes for',query_database:'Asked the database',run_strategy:'Tested a strategy:'},NOW={search_notes:'Searching the notes',query_database:'Asking the database',run_strategy:'Testing a strategy'},earlier=[];
  let ready=false,busy=false;
  const wait=ms=>new Promise(done=>setTimeout(done,ms));

  // The app sleeps when nobody asks, so it is woken as soon as the page opens.
  const slow=setTimeout(()=>{$('state').textContent='Waking up. The first answer can take up to a minute.'},3000);
  const awake=(async()=>{
    for(let i=0;i<40;i++){
      try{if((await (await fetch(`${ADDRESS}/health`)).json()).ready){ready=true;clearTimeout(slow);$('state').textContent='';return}}catch{/* still starting */}
      await wait(2000);
    }
    $('state').textContent='The chat is not answering right now. The morning note has the newest forecast.';throw new Error('asleep');
  })();awake.catch(()=>{});

  function show(box,{text,sources}){
    const place=make('p','','answer'),known=new Map(sources.map(source=>[source.number,source]));
    for(const part of text.split(/(\s?\[\d+\])/)){
      const source=known.get(Number(part.match(/^\s?\[(\d+)\]$/)?.[1]));
      if(!source){place.append(part.replace(/^\s?\[\d+\]$/,''));continue}
      const link=make('a',source.number);link.href=source.url;link.title=source.title;const up=make('sup');up.append(link);place.append(up);
    }
    box.append(place);
    if(sources.length){const list=make('ul','','sources');for(const {number,title,url} of sources){const item=make('li',`${number}. `),link=make('a',title);link.href=url;item.append(link);list.append(item)}box.append(list)}
  }

  // While one question is answered, no other can be sent.
  function lock(on){
    busy=on;$('send').disabled=$('question').disabled=on;$('send').textContent=on?'Answering…':'Ask';
    $('question').placeholder=on?'You can ask again when this one is answered':'Your question';
  }

  async function ask(question){
    if(busy)return;lock(true);$('tries').hidden=true;$('question').value='';
    const box=make('li'),work=make('details','','work'),status=make('summary','','now'),log=make('div'),writing=make('p','','answer');let thought=null;
    work.append(status,log);
    box.setAttribute('aria-busy','true');box.append(make('h2',question),work,writing);$('talk').append(box);box.scrollIntoView({block:'nearest'});
    const fail=text=>{writing.remove();box.append(make('p',text,'answer failed'))};
    // What it is doing right now, and for how many seconds. A click on it shows everything it thought and looked up.
    const began=Date.now();let doing=ready?'Thinking':'Waking up';
    const tick=()=>{const seconds=Math.floor((Date.now()-began)/1000);status.textContent=seconds?`${doing} · ${seconds} s`:doing};
    const say=text=>{doing=text;tick()},clock=setInterval(tick,250);tick();
    try{
      if(!ready){await awake;say('Thinking')}
      const response=await fetch(`${ADDRESS}/ask`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,earlier:earlier.slice(-6)}),signal:AbortSignal.timeout(100000)});
      if(!response.ok){const {detail}=await response.json();fail(typeof detail==='string'?detail:'That question could not be sent.');return}
      const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();let rest='',answered=false,written='';
      const write=text=>{written=text;writing.textContent=text.replace(/\s?\[\d+\]/g,'').replace(/\s?\[\d*$/,'')};
      for(;;){
        const {value,done}=await reader.read();if(done)break;
        const lines=(rest+value).split('\n');rest=lines.pop();
        for(const line of lines){
          const event=JSON.parse(line);
          if(event.type==='thinking'){
            if(!thought){thought=make('p');thought.raw='';log.append(thought)}
            thought.raw+=event.text;thought.textContent=thought.raw.replace(/\*\*/g,'').replace(/\n\s*/g,'\n').trim();
            say([...thought.raw.matchAll(/\*\*([^*]+)\*\*/g)].at(-1)?.[1]||'Thinking');
          }
          else if(event.type==='text'){write(written+event.text);say('Writing')}
          else if(event.type==='looked')say('Reading what it found');
          else if(event.type==='step'){
            write('');thought=null;say(NOW[event.tool]||'Looking it up');
            if(event.tool==='query_database')log.append(make('p',`${DOING[event.tool]}:`,'step'),make('pre',event.detail));
            else log.append(make('p',`${DOING[event.tool]||'Used'} ${event.tool==='search_notes'?`“${event.detail}”`:event.detail}`,'step'));
          }else if(event.type==='answer'){answered=true;writing.remove();show(box,event);earlier.push({role:'user',content:question},{role:'assistant',content:event.text.replace(/\s?\[\d+\]/g,'').slice(0,2000)})}
          else{answered=true;fail(event.text)}
        }
      }
      if(!answered)fail('The answer was cut off. Try asking again.');
    }catch{fail('The chat could not be reached. Try again in a moment.')}
    finally{clearInterval(clock);if(log.childElementCount){status.className='';status.textContent='What it thought and looked up'}else work.remove();box.removeAttribute('aria-busy');lock(false);if(matchMedia('(hover:hover)').matches)$('question').focus({preventScroll:true})}
  }
  $('form').addEventListener('submit',event=>{event.preventDefault();const question=$('question').value.trim();if(question.length>1)ask(question)});
  $('tries').addEventListener('click',event=>{const button=event.target.closest('button');if(button)ask(button.textContent)});
})();
