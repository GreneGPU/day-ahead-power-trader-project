// The map of western Denmark with live flows, and one forecast day drawn in three layers.
(() => {
  const $=id=>document.getElementById(id), whole=new Intl.NumberFormat('en-GB',{maximumFractionDigits:0});
  // Map units: 100 wide. A degree of longitude is shorter than one of latitude this far north.
  const X=lon=>(lon-6.2)*.556*28.5, Y=lat=>(58.35-lat)*28.5;
  // Where each cable lands in Denmark, where it leaves the map, and where its label sits.
  const cables={
    NO:{name:'Norway',from:[9.6,56.48],to:[8.1,58.1],label:[6.35,57.95]},
    SE:{name:'Sweden',from:[10.12,57.07],to:[11.75,57.6],label:[11.05,57.85]},
    GB:{name:'Great Britain',from:[9.13,55.49],to:[6.4,55.1],label:[6.25,55.52]},
    NL:{name:'Netherlands',from:[8.72,55.52],to:[7.1,54.5],label:[6.25,54.82]},
    DE:{name:'Germany',from:[9.28,55.02],to:[9.4,54.35],label:[9.65,54.5]},
    DK2:{name:'Eastern Denmark',from:[10.5,55.36],to:[11.9,55.45],label:[10.75,55.75]},
  };
  function drawMap(map){
    const dots=map.dots.map(([lon,lat,count])=>`<circle class="${count?'wind':'land'}" cx="${X(lon).toFixed(1)}" cy="${Y(lat).toFixed(1)}" r="${count?Math.min(.62,.3+count*.035).toFixed(2):.36}"/>`).join('');
    const lines=Object.entries(cables).map(([area,cable])=>`<path class="cable" id="cable${area}" d="M${X(cable.to[0])} ${Y(cable.to[1])}L${X(cable.from[0])} ${Y(cable.from[1])}"/><text x="${X(cable.label[0])}" y="${Y(cable.label[1])}">${cable.name}<tspan class="mw" id="mw${area}" x="${X(cable.label[0])}" dy="3.6"></tspan></text>`).join('');
    $('systemMap').innerHTML=dots+lines;
    $('turbines').textContent=whole.format(map.turbines);
  }
  function showNow(now){
    const {production,cables:flows}=now,row=(id,value)=>{$(id).innerHTML=`${whole.format(value)} <small>MW</small>`};
    row('nowWind',production.wind);row('nowSun',production.sun);row('nowPlants',production.plants);row('nowDemand',now.demand);
    row('nowCables',Math.abs(now.net_import));$('nowCablesText').textContent=now.net_import>=0?'More comes in than goes out':'More goes out than comes in';
    for(const [area,flow] of Object.entries(flows)){
      $(`cable${area}`).classList.add(...(Math.abs(flow)<10?[]:[flow>0?'in':'out']));
      $(`mw${area}`).textContent=Math.abs(flow)<10?'No flow':`${whole.format(Math.abs(flow))} MW ${flow>0?'in':'out'}`;
    }
    const time=new Date(now.measured_at).toLocaleString('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'long',hour:'2-digit',minute:'2-digit'});
    $('nowNote').textContent=`Measured ${time}, Danish time, by Energinet. Demand is what is produced plus what comes in, so it includes losses in the grid.`;
    $('systemMap').setAttribute('aria-label',`Map of western Denmark. ${Object.entries(flows).map(([area,flow])=>`${cables[area].name}: ${Math.abs(flow)} megawatts ${flow>=0?'in':'out'}`).join('. ')}.`);
  }
  function showPrice(prices){
    const now=Date.now(),row=prices.rows.filter(price=>Date.parse(price.time_utc)<=now).pop();
    if(!row||now-Date.parse(row.time_utc)>36e5)throw new Error('No current price');
    $('nowPrice').innerHTML=`${whole.format(row.price_dkk_mwh)} <small>DKK/MWh</small>`;
  }
  function showPriceToday(today){
    const danish=new Intl.DateTimeFormat('en-CA',{timeZone:'Europe/Copenhagen'}).format(new Date());
    if(today.day!==danish)return;  // never show yesterday's reasons as today's
    $('system-title').textContent='What set the price today';
    $('priceToday').textContent=`${new Date(`${today.day}T00:00Z`).toLocaleDateString('en-GB',{timeZone:'UTC',weekday:'long',day:'numeric',month:'long'})}. ${today.text}`;
    $('priceToday').hidden=false;
  }
  function showOutages({outages}){
    if(!outages.length)return;
    const borders={DE:'Lines to Germany',DK2:'Cable to eastern Denmark'},kinds={wind:'Wind farm',sun:'Solar park',plants:'Power plant'};
    $('outageList').replaceChildren(...outages.slice(0,6).map(outage=>{
      const item=document.createElement('li'),name=document.createElement('span'),amount=document.createElement('strong'),until=document.createElement('small');
      name.textContent=outage.kind==='cable'?borders[outage.name]||`Cable to ${cables[outage.name]?.name||outage.name}`:`${kinds[outage.kind]} ${outage.name}`;
      amount.textContent=`${whole.format(outage.missing_mw)}${outage.installed_mw?` of ${whole.format(outage.installed_mw)}`:''} MW`;
      until.textContent=`${outage.planned?'Planned':'Not planned'}, expected back ${new Date(outage.until).toLocaleDateString('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'long',year:'numeric'})}`;
      item.append(name,amount,until);return item;
    }));
    $('outages').hidden=false;
  }
  function chart(id,lines,{band,unit}){
    const canvas=$(id),box=canvas.getBoundingClientRect(),scale=devicePixelRatio||1,c=canvas.getContext('2d'),left=46,bottom=box.height-22,top=8;
    canvas.width=Math.round(box.width*scale);canvas.height=Math.round(box.height*scale);c.setTransform(scale,0,0,scale,0,0);
    const all=[...lines.flatMap(line=>line.values),...(band?[...band.low,...band.high]:[])],count=lines[0].values.length;
    const rough=(Math.max(...all)-Math.min(0,...all))/3,power=10**Math.floor(Math.log10(rough)),step=[1,2,5,10].map(n=>n*power).find(n=>n>=rough);
    const low=Math.floor(Math.min(0,...all)/step)*step,high=Math.ceil(Math.max(...all)/step)*step;
    const x=i=>left+i/(count-1)*(box.width-left-2),y=value=>bottom-(value-low)/(high-low)*(bottom-top);
    c.font='13px "Segoe UI",sans-serif';c.fillStyle='#9fa0a3';c.strokeStyle='#2a2d33';c.lineWidth=1;c.textAlign='right';
    for(let value=low;value<=high;value+=step){c.beginPath();c.moveTo(left,y(value));c.lineTo(box.width,y(value));c.stroke();c.fillText(whole.format(value),left-8,y(value)+4)}
    for(let hour=0;hour<=24;hour+=6){c.textAlign=hour===0?'left':hour===24?'right':'center';c.fillText(`${String(hour).padStart(2,'0')}:00`,Math.min(x(hour/24*(count-1)),box.width),box.height-4)}
    if(band){c.fillStyle='rgba(122,167,232,.25)';c.beginPath();band.high.forEach((value,i)=>c.lineTo(x(i),y(value)));for(let i=count-1;i>=0;i--)c.lineTo(x(i),y(band.low[i]));c.fill()}
    for(const line of lines){c.strokeStyle=line.color;c.lineWidth=line.width||1.8;c.setLineDash(line.dash||[]);c.beginPath();line.values.forEach((value,i)=>c.lineTo(x(i),y(value)));c.stroke()}
    c.setLineDash([]);
  }
  function drawDay(day){
    chart('layerData',[{values:day.wind,color:'#dda04f'},{values:day.solar,color:'#5fbf88'}],{});
    chart('layerPattern',[{values:day.habit,color:'#9fa0a3',dash:[5,4]},{values:day.forecast,color:'#7aa7e8'}],{});
    chart('layerRange',[{values:day.actual,color:'#f3f3ef'}],{band:day});
  }
  const get=url=>fetch(url).then(response=>{if(!response.ok)throw new Error();return response.json()});
  get('/data/story.json').then(story=>{
    drawMap(story.map);
    const {day}=story,held=day.actual.filter((value,i)=>value>=day.low[i]&&value<=day.high[i]).length/day.actual.length;
    $('layerDay').textContent=new Date(`${day.day}T00:00Z`).toLocaleDateString('en-GB',{timeZone:'UTC',day:'numeric',month:'long',year:'numeric'});
    $('layerHeld').textContent=`${Math.round(held*100)}%`;
    drawDay(day);addEventListener('resize',()=>drawDay(day));
    return get('/api/power-now').then(showNow);
  }).catch(()=>{$('nowNote').textContent='The live readings are not available right now.'});
  get('/api/outages').then(showOutages).catch(()=>{});
  // One after the other: both need the same prices, and the second then finds them already loaded.
  // Energinet can be busy for a minute, so each is tried once more after that.
  const patiently=url=>get(url).catch(()=>new Promise(resolve=>setTimeout(resolve,65e3)).then(()=>get(url)));
  patiently('/api/latest-dk1-prices').then(showPrice).catch(()=>{$('nowPrice').textContent='Not available'}).then(()=>patiently('/api/price-today')).then(showPriceToday).catch(()=>{});
})();
