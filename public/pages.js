// End of the front page: each link to another page gets a small drawing and a current number from that page's own data.
// Without the data the links still stand there with their plain text.
(() => {
  const list=document.querySelector('.pages-list'),WIDTH=300,HEIGHT=64;
  const get=url=>fetch(url).then(response=>{if(!response.ok)throw new Error(url);return response.json()});
  const date=(day,options={day:'numeric',month:'long'})=>new Date(`${day}T00:00Z`).toLocaleDateString('en-GB',{timeZone:'UTC',...options});
  const number=(value,digits=0)=>value.toLocaleString('en-GB',{minimumFractionDigits:digits,maximumFractionDigits:digits}).replace('-','−');
  const scale=(low,high)=>value=>(HEIGHT-1-(value-low)/(high-low||1)*(HEIGHT-2)).toFixed(1);
  const line=(values,y)=>values.map((value,i)=>`${i?'L':'M'}${(i/(values.length-1)*WIDTH).toFixed(1)} ${y(value)}`).join('');
  // One upright line per value, from zero.
  const sticks=(values,y)=>values.map((value,i)=>`M${((i+.5)/values.length*WIDTH).toFixed(1)} ${y(0)}V${y(value)}`).join('');
  const range=(...values)=>[Math.min(0,...values),Math.max(0,...values)];

  const pages={
    ships:async()=>{
      const strait=(await get('/data/straits.json')).straits.find(row=>row.name==='Strait of Hormuz');
      return {paths:[['#7aa7e8',line(strait.weeks,scale(...range(...strait.weeks)))]],
        text:`${number(strait.now,1)} tankers a day passed the Strait of Hormuz in the four weeks to ${date(strait.last_day)}. A year earlier it was ${number(strait.year_ago,1)}.`};
    },
    oil:async()=>{
      const {stock,estimates}=await get('/data/oil-storage.json'),values=stock.map(row=>row[1]),[day,estimate]=estimates.at(-1);
      return {paths:[['#dda04f',line(values,scale(...range(...values)))]],
        text:`About ${number(estimate,1)} million barrels at Cushing in the US on ${date(day)}, measured from the shadows in a free satellite image.`};
    },
    blackouts:async()=>{
      const {events}=(await get('/data/blackouts.json')).same_day,values=[...events].reverse().map(event=>event.price),y=scale(...range(...values));
      return {paths:[['#ee7d86',sticks(values.map(value=>Math.max(0,value)),y)],['#5fbf88',sticks(values.map(value=>Math.min(0,value)),y)]],
        text:`Pick a cable or a power plant, and see what losing it does to the price. Built on ${events.length} real failures.`};
    },
    reservoirs:async()=>{
      const {level,usual}=(await get('/data/reservoirs.json')).water,y=scale(...range(...level,...usual)),share=level.at(-1)/usual.at(-1)-1;
      return {paths:[['',line(usual,y),'usual'],['#f3f3ef',line(level,y)]],
        text:`Norway’s dams hold ${Math.abs(share)<.03?'about as much as usual':`${Math.round(Math.abs(share)*100)}% ${share<0?'less':'more'} than usual`} for the time of year. Danish power prices feel that through the cables.`};
    },
    morning:async()=>{
      const [{book,traded,first,live_from:live},{changes}]=await Promise.all([get('/data/paper/summary.json'),get('/data/paper/strategy.json')]);let total=0;
      const values=[0,...book.map(day=>total+=day)],sum=Math.abs(traded.total)>=1e6?`${number(Math.abs(traded.total)/1e6,1)} million`:number(Math.abs(traded.total));
      return {label:changes.every(change=>change.strategy==='All five')?'':'Paper profit, with the strategy in use each day',paths:[['#5fbf88',line(values,scale(...range(...values)))]],
        text:`The model explains its forecast every morning and trades on it: ${sum} DKK ${traded.total<0?'lost':'made'} on paper since ${date(first)}. The days before ${date(live)} were worked out afterwards.`};
    },
    benchmarks:async()=>{
      const {rules,days}=await get('/data/range-trading.json'),values=rules.battery.map(rule=>rule.now.profit).sort((a,b)=>b-a),y=scale(...range(...values)),won=values.filter(value=>value>0).length;
      return {paths:[['#5fbf88',sticks(values.map(value=>Math.max(0,value)),y)],['#ee7d86',sticks(values.map(value=>Math.min(0,value)),y)]],
        text:`${won===values.length?`All ${won}`:`${won} of ${values.length}`} fixed rules made money for a battery over ${days} days. See which, and what they risked.`};
    },
  };

  const show=(cell,{paths,text,label})=>{
    const svg=cell.querySelector('svg'),small=cell.querySelector('small');if(label)small.textContent=label;
    for(const [colour,d,kind] of paths){
      const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',d);
      if(kind)path.setAttribute('class',kind);else path.style.setProperty('--c',colour);svg.append(path);
    }
    small.hidden=false;cell.querySelector('p').textContent=text;
  };
  // Most visitors never need this data, so it waits until the end of the page is near.
  const near=new IntersectionObserver(entries=>{
    if(!entries.some(entry=>entry.isIntersecting))return;near.disconnect();
    for(const cell of list.children)pages[cell.dataset.page]?.().then(found=>show(cell,found)).catch(()=>{cell.querySelector('svg').remove()});
  },{rootMargin:'1200px'});
  near.observe(list);
})();
