// Energy ships: live tankers on a dotted map, and tanker counts through the world's straits.
(() => {
  const $=id=>document.getElementById(id),SVG='http://www.w3.org/2000/svg';
  const shape=(name,attributes,parent)=>{const node=document.createElementNS(SVG,name);for(const key in attributes)node.setAttribute(key,attributes[key]);if(parent)parent.append(node);return node};
  const get=url=>fetch(url).then(response=>{if(!response.ok)throw new Error();return response.json()});
  const one=new Intl.NumberFormat('en-GB',{minimumFractionDigits:1,maximumFractionDigits:1});
  const date=(value,options={day:'numeric',month:'long',year:'numeric'})=>new Date(value).toLocaleDateString('en-GB',{timeZone:'UTC',...options});
  const maps=get('/data/ship-maps.json');

  // The live map
  const places=[['Helsinki',24.94,60.17,-8,-10],['Tallinn',24.75,59.44,-8,24],['Stockholm',18.07,59.33,8,-8],['St Petersburg',30.31,59.94,-6,-14,'end'],['Primorsk',28.62,60.36,8,-8,'start','far'],['Ust-Luga',28.35,59.67,10,18,'start','far'],['Riga',24.1,57.35,8,-4,'start','far']];
  let chosen='';
  function drawSea(box){
    const [west,south,east,north]=box;return {x:lon=>(lon-west)/(east-west)*1000,y:lat=>(north-lat)/(north-south)*540};
  }
  function pick(ship){
    chosen=ship.name;
    document.querySelectorAll('.ship').forEach(node=>node.classList.toggle('on',node.dataset.name===chosen));
    document.querySelectorAll('#deep button').forEach(node=>node.setAttribute('aria-pressed',node.dataset.name===chosen));
    const speed=ship.speed===null?'speed not known':ship.speed<1?'lying still':`sailing at ${one.format(ship.speed)} knots`;
    $('picked').textContent=`${ship.name}: ${speed}${ship.draught?`, ${one.format(ship.draught)} metres deep`:''}.${ship.destination?` Reported destination: ${ship.destination}.`:' No destination reported.'}`;
  }
  function showShips(map,data){
    const {x,y}=drawSea(map.box),layer=$('shipLayer'),moving=ship=>ship.speed!==null&&ship.speed>=1;layer.replaceChildren();
    // Deepest last, so they lie on top.
    for(const ship of [...data.ships].reverse()){
      const node=shape('g',{class:'ship',transform:`translate(${x(ship.lon).toFixed(1)} ${y(ship.lat).toFixed(1)})`},layer);node.dataset.name=ship.name;
      if(moving(ship)&&ship.course!==null)shape('path',{d:'M0-10L6 8L0 4.5L-6 8Z',transform:`rotate(${ship.course})`},node);
      else shape('circle',{class:'still',r:4.5},node);
      shape('circle',{class:'hit',r:13},node);shape('title',{},node).textContent=ship.name;node.addEventListener('click',()=>pick(ship));
    }
    const time=new Date(data.updated_at).toLocaleString('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'long',hour:'2-digit',minute:'2-digit'});
    $('liveText').textContent=data.ships.length?`${data.ships.length} tankers heard in the last hour, ${data.moving} of them sailing. Updated ${time}, Danish time.`:'No tankers were heard in the last hour, so the source is probably having trouble.';
    $('deep').replaceChildren(...data.ships.filter(ship=>ship.draught).slice(0,6).map(ship=>{
      const item=document.createElement('li'),button=document.createElement('button'),name=document.createElement('span'),depth=document.createElement('b'),to=document.createElement('small');
      button.type='button';button.dataset.name=ship.name;name.textContent=ship.name;depth.textContent=`${one.format(ship.draught)} m`;to.textContent=ship.destination?`Destination: ${ship.destination}`:'No destination reported';
      button.append(name,depth,to);button.addEventListener('click',()=>pick(ship));item.append(button);return item;
    }));
    const again=data.ships.find(ship=>ship.name===chosen);
    if(again)pick(again);else{chosen='';$('picked').textContent=data.ships.length?'Pick a ship on the map or in the list.':''}
  }
  maps.then(map=>{
    const {x,y}=drawSea(map.box),sea=$('seaMap');
    shape('path',{class:'land',d:map.baltic.map(([lon,lat])=>`M${(x(lon)-3).toFixed(0)} ${y(lat).toFixed(0)}a3 3 0 1 0 6 0a3 3 0 1 0-6 0`).join('')},sea);
    shape('g',{id:'shipLayer'},sea);
    for(const [name,lon,lat,dx,dy,anchor='start',far=''] of places){const text=shape('text',{x:x(lon)+dx,y:y(lat)+dy,'text-anchor':anchor,class:far,style:'paint-order:stroke;stroke:#15161a;stroke-width:5px;pointer-events:none'},sea);text.textContent=name}
    const refresh=()=>get('/api/ships').then(data=>showShips(map,data)).catch(()=>{if(!$('shipLayer').childNodes.length)$('liveText').textContent='The live positions are not available right now.'});
    refresh();setInterval(()=>{if(!document.hidden)refresh()},12e4);
  }).catch(()=>{$('liveText').textContent='The map could not be loaded. Reload the page to try again.'});

  // One tanker that crossed Hormuz without its signal. Places are approximate, from news reports.
  get('/data/hormuz-tanker.json').then(({box,land})=>{
    const [west,south,east,north]=box,x=lon=>(lon-west)/(east-west)*600,y=lat=>(north-lat)/(north-south)*560,map=$('lostMap'),at=(lon,lat)=>`${x(lon).toFixed(0)} ${y(lat).toFixed(0)}`;
    shape('path',{class:'land',d:land.map(([lon,lat])=>`M${(x(lon)-3).toFixed(0)} ${y(lat).toFixed(0)}a3 3 0 1 0 6 0a3 3 0 1 0-6 0`).join('')},map);
    shape('path',{class:'gone',d:`M${at(54.9,25.55)}C${at(55.6,26.2)} ${at(56.1,26.75)} ${at(56.5,26.6)}S${at(56.8,25.2)} ${at(58.4,24.2)}`},map);
    for(const [lon,lat] of [[54.9,25.55],[58.4,24.2]])shape('circle',{class:'heard',cx:x(lon),cy:y(lat),r:8},map);
    for(const [name,lon,lat,anchor] of [['Signal stops',54.75,25.62,'end'],['Signal back',58.4,24.42,'middle'],['Dubai',55.3,25.0],['Muscat',58.35,23.4,'end'],['Hormuz',56.75,26.75],['Iran',55.6,27.6],['Oman',56.8,23.0]]){
      const text=shape('text',{x:x(lon),y:y(lat),'text-anchor':anchor||'start',style:'paint-order:stroke;stroke:#15161a;stroke-width:6px'},map);text.textContent=name;
    }
  }).catch(()=>{});

  // The straits
  let data,shown=0;
  const change=row=>{const share=Math.round((row.now/row.year_ago-1)*100);return share===0?'0%':`${share>0?'+':'\u2212'}${Math.abs(share)}%`};
  function drawChart(){
    const row=data.straits[shown],canvas=$('chart'),rect=canvas.getBoundingClientRect(),scale=devicePixelRatio||1,c=canvas.getContext('2d'),left=34,bottom=rect.height-24,top=8;
    canvas.width=Math.round(rect.width*scale);canvas.height=Math.round(rect.height*scale);c.setTransform(scale,0,0,scale,0,0);
    const highest=Math.max(...row.weeks),step=[2,5,10,20,25,50].find(size=>highest/size<=5)||50,high=Math.ceil(highest/step)*step,start=Date.parse(data.first_week);
    const x=i=>left+i/(row.weeks.length-1)*(rect.width-left-4),y=value=>bottom-value/high*(bottom-top);
    c.font='13px "Segoe UI",sans-serif';c.fillStyle='#9fa0a3';c.strokeStyle='#2a2d33';c.lineWidth=1;c.textAlign='right';
    for(let value=0;value<=high;value+=step){c.beginPath();c.moveTo(left,y(value));c.lineTo(rect.width,y(value));c.stroke();c.fillText(value,left-8,y(value)+4)}
    c.textAlign='center';const last=new Date(start+row.weeks.length*6048e5).getUTCFullYear();
    for(let year=2019;year<=last;year+=rect.width<500?2:1)c.fillText(year,Math.min(Math.max(x((Date.parse(`${year}-01-01`)-start)/6048e5),left+16),rect.width-18),rect.height-5);
    c.strokeStyle='#dda04f';c.lineWidth=1.7;c.beginPath();let open=false;
    row.weeks.forEach((value,i)=>{if(value===null){open=false;return}c[open?'lineTo':'moveTo'](x(i),y(value));open=true});c.stroke();
  }
  function choose(index){
    shown=index;const row=data.straits[index];
    document.querySelectorAll('.rank-row').forEach((node,i)=>node.setAttribute('aria-pressed',i===index));
    document.querySelectorAll('#world .strait').forEach((node,i)=>node.classList.toggle('on',i===index));
    $('chartTitle').textContent=`${row.name}, tankers a day, average of each week`;
    $('straitText').textContent=`${one.format(row.now)} tankers a day in the four weeks to ${date(row.last_day)}, against ${one.format(row.year_ago)} a year earlier.`;
    $('warning').hidden=row.name!=='Strait of Hormuz';
    drawChart();
  }
  Promise.all([maps,get('/data/straits.json')]).then(([map,loaded])=>{
    data=loaded;const world=$('world'),x=lon=>(lon+180)*2,y=lat=>(78-lat)*2;
    shape('path',{class:'land',d:map.world.map(([lon,lat])=>`M${(x(lon)-1.6).toFixed(1)} ${y(lat).toFixed(1)}a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0`).join('')},world);
    data.straits.forEach((row,index)=>{
      const circle=shape('circle',{class:'strait',cx:x(row.lon),cy:y(row.lat),r:(3+Math.sqrt(row.now)*1.05).toFixed(1)},world);
      shape('title',{},circle).textContent=`${row.name}: ${one.format(row.now)} a day`;circle.addEventListener('click',()=>choose(index));
      const button=document.createElement('button');button.type='button';button.className='rank-row';
      for(const [text,name] of [[row.name,''],[one.format(row.now),''],[change(row),'change']]){const cell=document.createElement('span');cell.textContent=text;cell.className=name;button.append(cell)}
      button.addEventListener('click',()=>choose(index));$('straitList').append(button);
    });
    choose(0);addEventListener('resize',drawChart);
  }).catch(()=>{$('chartTitle').textContent='The strait counts could not be loaded. Reload the page to try again.'});
})();
