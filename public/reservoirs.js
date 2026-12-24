// Stored energy: Norway's reservoirs with a forecast, the five price areas as tanks, and Denmark's gas stores.
(() => {
  const $=id=>document.getElementById(id),WEEK=6048e5,time=day=>Date.parse(`${day}T00:00Z`);
  const date=(value,options={day:'numeric',month:'long',year:'numeric'})=>new Date(value).toLocaleDateString('en-GB',{timeZone:'UTC',...options});
  const one=value=>value.toFixed(1),percent=share=>`${Math.round(share*100)}%`;
  function chart(id,series,ahead=[],step){
    const canvas=$(id),box=canvas.getBoundingClientRect(),scale=devicePixelRatio||1,c=canvas.getContext('2d'),left=34,bottom=box.height-24,top=8;
    canvas.width=Math.round(box.width*scale);canvas.height=Math.round(box.height*scale);c.setTransform(scale,0,0,scale,0,0);
    const coming=series.coming||{low:[],usual:[],high:[]},low=[...series.low,...coming.low],usual=[...series.usual,...coming.usual],high=[...series.high,...coming.high];
    const count=low.length,start=time(series.first),highest=Math.ceil(Math.max(...high,...series.level)/step)*step;
    const x=i=>left+i/(count-1)*(box.width-left-2),y=value=>bottom-value/highest*(bottom-top);
    const area=(from,below,above,colour)=>{c.fillStyle=colour;c.beginPath();above.forEach((value,i)=>c.lineTo(x(from+i),y(value)));for(let i=below.length-1;i>=0;i--)c.lineTo(x(from+i),y(below[i]));c.fill()};
    const line=(from,values,colour,width,dash=[])=>{c.strokeStyle=colour;c.lineWidth=width;c.setLineDash(dash);c.beginPath();values.forEach((value,i)=>c.lineTo(x(from+i),y(value)));c.stroke();c.setLineDash([])};
    area(0,low,high,'#23262d');
    c.font='13px "Segoe UI",sans-serif';c.fillStyle='#9fa0a3';c.lineWidth=1;c.textAlign='right';
    for(let value=0;value<=highest;value+=step){c.strokeStyle='#30333b';c.beginPath();c.moveTo(left,y(value));c.lineTo(box.width,y(value));c.stroke();c.fillText(value,left-8,y(value)+4)}
    const day=new Date(start);let year=day.getUTCFullYear(),month=Math.ceil((day.getUTCMonth()+1)/3)*3,free=left;
    for(let at=Date.UTC(year,month,1);at<start+(count-1)*WEEK;month+=box.width<560?6:3,at=Date.UTC(year,month,1)){
      const label=date(at,{month:'short',year:'numeric'}),half=c.measureText(label).width/2,place=x((at-start)/WEEK);
      if(place-half>free&&place+half<box.width){c.textAlign='center';c.fillText(label,place,box.height-5);free=place+half+10}
    }
    line(0,usual,'#9fa0a3',1.4,[5,4]);
    const last=series.level.length-1,now=series.level[last];
    if(ahead.length){area(last,[now,...ahead.map(row=>row.low)],[now,...ahead.map(row=>row.high)],'rgba(122,167,232,.35)');line(last,[now,...ahead.map(row=>row.middle)],'#7aa7e8',2,[5,3])}
    line(0,series.level,'#f3f3ef',2);
  }
  // Each area is a tank in text characters. Its width follows how much it can hold, so the water's area is the energy.
  function drawTanks(areas){
    const rows=16,total=areas.reduce((sum,area)=>sum+area.capacity,0),lines=Array.from({length:rows+2},()=>'');
    const mark=(kind,text)=>`<span class="${kind}">${text}</span>`;
    areas.forEach((area,index)=>{
      const width=Math.max(5,Math.round(area.capacity/total*70)),surface=rows-Math.round(area.full*rows),usual=rows-Math.round(area.usual*rows);
      for(let row=0;row<rows;row++){
        let text;
        if(row===usual)text=mark('u','='.repeat(width));
        else if(row===surface)text=mark('t','~'.repeat(width));
        else if(row>surface)text=mark('w',Array.from({length:width},(_,i)=>'~-.-'[(i+row*3+Math.floor(i/5))%4]).join(''));
        else text=' '.repeat(width);
        lines[row]+=`|${text}|  `;
      }
      lines[rows]+=`+${'-'.repeat(width)}+  `;
      const name=area.area,space=width+2-name.length;lines[rows+1]+=`${' '.repeat(Math.floor(space/2))}${mark('n',name)}${' '.repeat(Math.ceil(space/2))}  `;
    });
    const picture=document.createElement('pre');picture.innerHTML=lines.join('\n');$('tanks').replaceChildren(picture);
  }
  // One bar for the same week of every year, this year in white, and the usual level as a dashed line.
  function everyYear(id,{years,usual},unit,write){
    const figure=$(id),{year,level}=years,now=level.at(-1),top=Math.max(...level),less=year.filter((_,i)=>i<year.length-1&&level[i]<now),count=year.length;
    const list=names=>names.length<2?String(names[0]):`${names.slice(0,-1).join(', ')} and ${names.at(-1)}`,step=top?100/top:0;
    figure.querySelector('span').textContent=`${!less.length?`This year is the lowest since ${year[0]}.`:less.length===count-1?`This year is the highest since ${year[0]}.`:less.length<5?`Since ${year[0]}, only ${list(less)} ${less.length>1?'were':'was'} lower.`:`${less.length} of the ${count-1} years before were lower.`} The dashed line is the usual level.`;
    const bars=year.map((name,i)=>{const bar=document.createElement('div'),mark=document.createElement('i');
      bar.style.setProperty('--h',`${level[i]*step}%`);bar.append(mark);if(i===count-1)bar.className='now';
      if(i===count-1||i===0||(name%5===0&&i>2&&i<count-3)){const label=document.createElement('small');label.textContent=name;bar.append(label)}return bar});
    const line=document.createElement('hr');line.style.setProperty('--h',`${usual.at(-1)*step}%`);
    // One label above the bars: this year's value, or the year pointed at. Kept inside the chart at both ends.
    const plot=figure.querySelector('.bars'),label=document.createElement('b');plot.replaceChildren(...bars,line,label);
    const say=i=>{label.textContent=`${year[i]}: ${write(level[i])} ${unit}`;const middle=bars[i].offsetLeft+bars[i].offsetWidth/2;label.style.left=`${Math.max(0,Math.min(plot.clientWidth-label.offsetWidth,middle-label.offsetWidth/2))}px`};
    const pick=event=>{const i=bars.indexOf(event.target.closest('.bars div'));if(i>=0)say(i)};
    plot.addEventListener('pointerover',pick);plot.addEventListener('click',pick);plot.addEventListener('pointerleave',event=>{if(event.pointerType==='mouse')say(count-1)});
    addEventListener('resize',()=>say(count-1));say(count-1);document.fonts?.ready.then(()=>say(count-1));
    figure.querySelector('tbody').replaceChildren(...year.map((name,i)=>{const row=document.createElement('tr');for(const text of [name,write(level[i])]){const cell=document.createElement('td');cell.textContent=text;row.append(cell)}return row}));
  }
  const compare=(now,usual)=>Math.abs(now/usual-1)<.03?'about as much as usual':`${percent(Math.abs(now/usual-1))} ${now<usual?'less':'more'} than usual`;
  function table(id,rows){$(id).replaceChildren(...rows.map(cells=>{const row=document.createElement('tr');for(const cell of cells){const td=document.createElement('td'),[text,kind]=Array.isArray(cell)?cell:[cell,''];td.textContent=text;if(kind)td.className=kind;row.append(td)}return row}))}
  // The rain of five days, by area. The forecast is a straight line in the amount of rain, so two points give any other.
  function showRain({areas,rain_days:days,rain_until:until}){
    if(!areas.every(area=>area.rain)){$('rainText').textContent='No weather forecast could be fetched this week.';return}
    const short={day:'numeric',month:'long'},two=value=>value.toFixed(2),level=(area,share)=>Math.max(0,Math.min(area.capacity,area.rain.dry+(area.rain.middle-area.rain.dry)*share));
    const most=[...areas].sort((a,b)=>b.rain.rain-a.rain.rain)[0],helped=[...areas].sort((a,b)=>(b.rain.middle-b.rain.dry)-(a.rain.middle-a.rain.dry))[0],frozen=1-most.rain.as_rain/most.rain.rain;
    $('rainText').textContent=`Most is forecast in the ${most.name.toLowerCase()}: ${Math.round(most.rain.rain)} mm from ${date(time(days[0]),short)} to ${date(time(days[1]),short)}, where ${Math.round(most.rain.usual_rain)} is usual. ${frozen>.5?`But ${percent(frozen)} of it falls as snow, which only reaches the dams when it melts.`:'Most of it falls as rain, so it reaches the dams soon.'} ${helped.rain.middle-helped.rain.dry>.05?`The rain adds most in the ${helped.name.toLowerCase()}, about ${two(helped.rain.middle-helped.rain.dry)} TWh.`:'It adds little anywhere.'}`;
    $('rainWhen').textContent=date(time(until),{day:'numeric',month:'short'})+', TWh';
    const show=()=>{
      const share=$('rainShare').value/100,said=share===1?'as forecast':share===0?'no rain at all':share===2?'twice as much':`${Math.round(share*100)}%`;
      $('rainShareText').textContent=said;$('rainShare').setAttribute('aria-valuetext',said);
      table('rainRows',areas.map(area=>{const then=level(area,share),change=then-area.now;return [`${area.name} (${area.area})`,two(area.now),two(then),[`${change<0?'\u2212':'+'}${two(Math.abs(change))}`,change<0?'less':'more-water'],String(Math.round(area.rain.rain*share)),String(Math.round(area.rain.as_rain*share)),String(Math.round(area.rain.usual_rain))]}));
      const sum=pick=>areas.reduce((total,area)=>total+pick(area),0),change=sum(area=>level(area,share)-area.now),dry=sum(area=>level(area,share)-level(area,0));
      $('rainTotal').textContent=`In all, Norway ${change<0?'loses':'gains'} ${one(Math.abs(change))} TWh in two weeks.${share>0?` Without the rain it would ${sum(area=>level(area,0)-area.now)<0?'lose':'gain'} ${one(Math.abs(sum(area=>level(area,0)-area.now)))}.`:''}`;
    };
    $('rainShare').addEventListener('input',show);show();$('rainBox').hidden=false;
    const better=areas.filter(area=>area.rain.miss<area.rain.miss_without).length,south=areas.find(area=>area.area==='NO2').rain;
    $('rainNote').textContent=`Rain and snow at the hydropower lakes of each area. Over ${south.weeks} weeks since 2024, knowing the weather forecast made the expected level better in ${better===areas.length?'all five areas':`${better} of the five areas`}. For the south-west it was off by ${two(south.miss)} TWh on average, against ${two(south.miss_without)} without it. Far more or less rain than the model has seen is a guess.`;
  }
  fetch('/data/reservoirs.json').then(response=>{if(!response.ok)throw new Error();return response.json()}).then(data=>{
    const {water,ahead,areas,gas,snow,scores}=data,now=water.level.at(-1),usual=water.usual.at(-1),end=ahead.at(-1),lowest=water.low.at(-1);
    $('waterText').textContent=`On ${date(time(water.last))} the dams held ${one(now)} TWh, ${percent(water.full)} of what they have room for and ${compare(now,usual)} for the time of year. ${now<lowest?'That is lower than in any of the 20 years before.':`The lowest level at this time in the 20 years before was ${one(lowest)}.`}`;
    $('stored').textContent=`${one(now)} TWh`;$('usual').textContent=`${one(usual)} TWh`;$('later').textContent=`${one(end.low)} to ${one(end.high)} TWh`;$('waterFigures').hidden=false;
    const gap=area=>area.full-area.usual,sorted=[...areas].sort((a,b)=>gap(a)-gap(b)),dry=sorted[0],wet=sorted.at(-1),south=areas.find(area=>area.area==='NO2');
    $('areasText').textContent=`Norway is five price areas, and the lines between them can only carry so much. The cable to Denmark starts in the south-west (NO2), which is ${percent(south.full)} full against a usual ${percent(south.usual)}. ${dry===south?'No other area is as far below normal.':`Furthest below normal is ${dry.area}, at ${percent(dry.full)} against ${percent(dry.usual)}.`}${gap(wet)>.03?` ${wet.area} has more than usual: ${percent(wet.full)} against ${percent(wet.usual)}.`:''}`;
    drawTanks(areas);
    table('areaRows',areas.map(area=>[`${area.name} (${area.area})`,one(area.capacity),[percent(area.full),gap(area)<-.03?'less':gap(area)>.03?'more-water':''],percent(area.usual)]));
    showRain(data);
    const lying=snow.level.at(-1);
    $('snowText').textContent=`This is next spring’s water. Where the lakes are, the snow held ${Math.round(lying)} mm of water on ${date(time(snow.last)+3*864e5)}, ${compare(lying,snow.usual.at(-1))} for the time of year.${lying<snow.low.at(-1)?' That is less than in any of the 20 years before.':''}`;
    const stock=gas.level.at(-1);
    $('gasText').textContent=`The two underground stores held ${one(stock)} TWh on ${date(time(gas.last))}, ${compare(stock,gas.usual.at(-1))} for the time of year. Gas often sets the power price when there is little wind.`;
    everyYear('waterYears',water,'TWh',one);everyYear('snowYears',snow,'mm',value=>String(Math.round(value)));everyYear('gasYears',gas,'TWh',one);
    const first=scores[0],last=scores.at(-1);
    $('scoreSince').textContent=`${first.weeks} weeks since ${date(time(data.scored_since),{month:'long',year:'numeric'})}, as if made at the time`;
    $('scoreText').textContent=`One week ahead it is off by ${first.middle.toFixed(2)} TWh on average, against ${first.usual.toFixed(2)} for simply using the usual change. The weather forecast helps most in the first weeks. Eight weeks ahead it is ${last.middle.toFixed(2)} against ${last.usual.toFixed(2)}.${data.uses_weather_forecast?'':' No weather forecast could be fetched this week, so the forecast above was made without one.'}`;
    table('scoreRows',scores.filter(row=>[1,2,4,8].includes(row.weeks_ahead)).map(row=>[String(row.weeks_ahead),row.middle.toFixed(2),row.without.toFixed(2),row.usual.toFixed(2),row.same.toFixed(2),percent(row.inside)]));
    const long=data.longer[0],far=data.longer.at(-1);
    $('longerText').textContent=`Weather forecasts are only saved since 2024. Without them the test goes back to ${data.longer_since}: over ${long.weeks} weeks it was off by ${long.without.toFixed(2)} TWh one week ahead against ${long.usual.toFixed(2)} for the usual change, and by ${far.without.toFixed(2)} against ${far.usual.toFixed(2)} eight weeks ahead.`;
    const draw=()=>{chart('waterChart',water,ahead,20);chart('snowChart',snow,[],200);chart('gasChart',gas,[],2)};draw();addEventListener('resize',draw);
  }).catch(()=>{$('waterText').textContent='The figures could not be loaded. Reload the page to try again.'});
})();
