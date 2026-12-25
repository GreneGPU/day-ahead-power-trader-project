// What a failed cable or power plant does to the price, to the flow-based market, and what a blackout costs.
(() => {
  const $=id=>document.getElementById(id),whole=new Intl.NumberFormat('en-GB',{maximumFractionDigits:0}),KRONER=7.46;
  const tens=value=>whole.format(Math.abs(value)>=100?Math.round(value/10)*10:Math.round(value));
  const signed=value=>`${tens(value)==='0'||tens(value)==='-0'?'':value>0?'+':'\u2212'}${tens(Math.abs(value))}`;
  const minus=value=>whole.format(value).replace('-','\u2212');
  const money=kroner=>{const million=Math.abs(kroner)/1e6;return million>=1000?`${(million/1000).toFixed(1)} billion kroner`:million>=9.95?`${whole.format(million)} million kroner`:million>=.1?`${million.toFixed(1)} million kroner`:'less than 100,000 kroner'};
  const AREAS={DK1:{name:'Western Denmark',ready:700},DK2:{name:'Eastern Denmark',ready:600}};
  // bit: its place in the flow-based calculation. Britain is sold in its own auction, and Øresund is part of one shared grid.
  const CABLES=[
    {id:'NO',area:'DK1',now:'NO',past:'Norway',name:'Norway, Skagerrak',size:1632,bit:0},
    {id:'SE',area:'DK1',now:'SE',past:'Sweden',name:'Sweden, Konti-Skan',size:715,bit:1},
    {id:'NL',area:'DK1',now:'NL',past:'Netherlands',name:'The Netherlands, Cobra',size:700,bit:2},
    {id:'GB',area:'DK1',now:'GB',past:'GreatBritain',name:'Britain, Viking Link',size:1400},
    {id:'DE',area:'DK1',now:'DE',past:'Germany',name:'Germany, lines from Jutland',size:2500,bit:3},
    {id:'BELT',area:'DK1',other:'DK2',now:'DK2',past:'GreatBelt',name:'Great Belt, between west and east',size:600,bit:4},
    {id:'SE4',area:'DK2',now:'SE',past:'Sweden',name:'Sweden, \u00d8resund',size:1700},
    {id:'KO',area:'DK2',now:'DE',past:'Germany',name:'Germany, Kontek and Kriegers Flak',size:985,bit:5},
  ];
  const PLANTS=[
    {id:'SKV3',area:'DK1',name:'Sk\u00e6rb\u00e6k 3, wood chips and gas',size:427},{id:'B3',area:'DK1',name:'Nordjylland 3, coal',size:412},{id:'SSV3',area:'DK1',name:'Studstrup 3, wood pellets',size:373},
    {id:'AVV2',area:'DK2',name:'Aved\u00f8re 2, biomass and gas',size:478},{id:'AVV1',area:'DK2',name:'Aved\u00f8re 1, wood pellets',size:254},{id:'AMV4',area:'DK2',name:'Amager 4, wood chips',size:150},
    {id:'HR3',area:'DK1',name:'Horns Rev 3, wind',size:407},{id:'ANH',area:'DK1',name:'Anholt, wind',size:400},{id:'KF',area:'DK2',name:'Kriegers Flak, wind',size:605},
  ];
  const PLACES={Norway:'Cable to Norway',Sweden:'Cable to Sweden',Netherlands:'Cable to the Netherlands',GreatBritain:'Cable to Britain',GreatBelt:'Great Belt cable',Germany:'Cable to Germany',SSV3:'Studstrup 3',SKV3:'Sk\u00e6rb\u00e6k 3','Sk\u00e6rb\u00e6kv\u00e6rket':'Sk\u00e6rb\u00e6k 3',B3:'Nordjylland 3',AVV1:'Aved\u00f8re 1',AVV2:'Aved\u00f8re 2','Blok 4':'Amager 4'};
  let data,when='usual',live=null,reduced={};
  const out=new Set(['NL']);

  const moment=()=>when==='now'?live:data.situations[when];
  const flow=cable=>moment()[cable.area].cables[when==='now'?cable.now:cable.past]||0;
  const power=plant=>when==='now'&&reduced[plant.id]?Math.max(0,plant.size-reduced[plant.id]):plant.size;

  function drawPicks(){
    const group=(title,rows)=>`<fieldset><legend>${title}</legend>${rows.map(row=>`<label class="pick"><input type="checkbox" value="${row.id}"${out.has(row.id)?' checked':''}><span>${row.name}</span><small data-of="${row.id}"></small></label>`).join('')}</fieldset>`;
    $('picks').innerHTML=group('Cables and lines',CABLES)+group('Power plants and wind farms',PLANTS);
    $('picks').addEventListener('change',event=>{event.target.checked?out.add(event.target.value):out.delete(event.target.value);update()});
  }
  function showAmounts(){
    for(const cable of CABLES){
      const mw=Math.round(flow(cable)),way=cable.other?(mw>0?'to the west':'to the east'):mw>0?'in':'out';
      document.querySelector(`[data-of="${cable.id}"]`).textContent=Math.abs(mw)<10?'no flow':`${whole.format(Math.abs(mw))} MW ${way}`;
    }
    for(const plant of PLANTS)document.querySelector(`[data-of="${plant.id}"]`).textContent=power(plant)?`${whole.format(power(plant))} MW`:'already down';
  }

  // Megawatts lost in one area: power it was making, power it was getting, and power it was sending away.
  function lost(area){
    const sum={plant:0,into:0,away:0};
    for(const plant of PLANTS)if(out.has(plant.id)&&plant.area===area)sum.plant+=power(plant);
    for(const cable of CABLES)if(out.has(cable.id)&&(cable.area===area||cable.other===area)){
      const mw=cable.area===area?flow(cable):-flow(cable);
      if(mw>0)sum.into+=mw;else sum.away-=mw;
    }
    return sum;
  }
  function effects(area){
    const gone=lost(area),day=data.same_day,per=data.days_after[area],net=gone.plant+gone.into-gone.away;
    const first=Math.abs(net)<50?{price:0,range:null}:net>0?{price:net*day.per_mw,range:day.per_mw_range.map(v=>v*net)}:{price:day.long.average,range:day.long.range};
    const add=pick=>(gone.plant*pick(per.plant)+gone.into*pick(per.cable_in)+gone.away*pick(per.cable_out))/1000;
    return {gone,net,first,firstCost:Math.abs(net)*2*Math.abs(first.price)*KRONER,after:add(v=>v.middle),range:[add(v=>v.range[0]),add(v=>v.range[1])],
      afterCost:add(v=>v.middle)*moment()[area].demand*24*KRONER};
  }
  const price=value=>`<strong>${signed(value)} <small>EUR/MWh</small></strong>`,between=([low,high])=>`likely between ${signed(low)} and ${signed(high)}`;
  function showResult(){
    const parts=[];
    for(const area of Object.keys(AREAS)){
      const found=effects(area),{gone,net}=found,all=gone.plant+gone.into+gone.away;
      if(all<10)continue;
      const short=net>=50,long=net<=-50,warnings=[];
      if(short&&net>data.same_day.short.largest_mw)warnings.push(`No failure in the data was this large. The biggest was ${whole.format(data.same_day.short.largest_mw)} MW, so the first number is a guess.`);
      if(net>AREAS[area].ready)warnings.push(`Energinet plans for losing up to ${AREAS[area].ready} MW here at once. Beyond that, some people could lose power.`);
      parts.push(`<section class="area"><h3>${AREAS[area].name} <small>${short?`is short of ${whole.format(net)} MW`:long?`is left with ${whole.format(-net)} MW too much`:'comes out about even'}</small></h3>
        <div class="effect"><span>First two hours,<br>balancing price</span><div>${found.first.range?`${price(found.first.price)}<p>${between(found.first.range)}. ${short?`Replacing the power costs about ${money(found.firstCost)} extra.`:`The power that cannot get out is worth about ${money(found.firstCost)} less.`}</p>`:'<strong>About the same</strong>'}</div></div>
        <div class="effect"><span>Each day until it is repaired, auction price</span><div>${Math.abs(found.after)<.5?'<strong>About the same</strong>':price(found.after)}<p>${between(found.range)}. ${found.after>=.5?`Everyone who buys power pays about ${money(found.afterCost)} more a day.`:found.after<=-.5?`Everyone who buys power pays about ${money(found.afterCost)} less a day.`:''}</p></div></div>
        ${warnings.map(text=>`<p class="warn">${text}</p>`).join('')}</section>`);
    }
    $('result').innerHTML=parts.join('')||`<p>${out.size?'Nothing is flowing there in this hour, so losing it changes little right away.':'Pick a cable or a power plant to see what losing it does.'}</p>`;
  }

  const REACH=[['Western Denmark, import',0],['Western Denmark, export',1],['Eastern Denmark, import',2],['Eastern Denmark, export',3]];
  function showReach(){
    const left=data.flow_based.left,mask=CABLES.reduce((sum,cable)=>out.has(cable.id)&&cable.bit!==undefined?sum+(1<<cable.bit):sum,0),whole_=left[0],now=left[mask],top=Math.max(...whole_);
    $('reach').innerHTML=REACH.map(([name,i])=>`<li><span>${name}</span><div><i style="display:block;--w:${whole_[i]/top*100}%;--l:${now[i]/whole_[i]*100}%"></i></div><strong>${whole.format(now[i])} MW<small>${whole_[i]-now[i]>=1?`${whole.format(whole_[i]-now[i])} less`:''}</small></strong></li>`).join('');
    const outside=CABLES.filter(cable=>out.has(cable.id)&&cable.bit===undefined).map(cable=>cable.id==='GB'?'The cable to Britain has its own auction, so it is not part of this.':'The \u00d8resund lines are part of the shared Swedish and Danish grid and cannot simply be removed here, so they are not counted.');
    $('reachNote').textContent=[mask?'The most that can come in or go out, for what you picked above. The striped part is lost.':'The most that can come in or go out. Pick a cable above to see it change.',...outside].join(' ');
  }
  function update(){showAmounts();showResult();showReach()}

  function drawReal(){
    const {long,events,per_mw}=data.same_day;
    const svg=$('realChart'),narrow=svg.parentElement.clientWidth<560,W=narrow?380:900,H=narrow?360:400,left=narrow?50:64,right=12,top=26,bottom=H-44,lowX=-1050,highX=700,lowY=-200,highY=1200;
    const x=v=>left+(v-lowX)/(highX-lowX)*(W-left-right),y=v=>bottom-(v-lowY)/(highY-lowY)*(bottom-top);
    svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
    let art='';
    for(let v=0;v<=1200;v+=300)art+=`<line x1="${left}" x2="${W-right}" y1="${y(v)}" y2="${y(v)}" stroke="${v?'#2a2d33':'#4a4f59'}"/><text x="${left-10}" y="${y(v)+4}" text-anchor="end">${v?`+${whole.format(v)}`:0}</text>`;
    art+=`<line x1="${x(0)}" x2="${x(0)}" y1="${top}" y2="${bottom}" stroke="#4a4f59"/>`;
    for(const v of narrow?[-1000,0,500]:[-1000,-500,0,500])art+=`<text x="${x(v)}" y="${bottom+20}" text-anchor="middle">${whole.format(Math.abs(v))}${v===0?' MW':''}</text>`;
    art+=`<text x="${x(0)-14}" y="${bottom+40}" text-anchor="end">\u2190 way out lost</text><text x="${x(0)+14}" y="${bottom+40}">power lost \u2192</text><text x="0" y="12">EUR/MWh above the auction price</text>`;
    art+=`<path d="M${x(lowX)} ${y(long.average)}L${x(0)} ${y(long.average)}M${x(0)} ${y(0)}L${x(highX)} ${y(highX*per_mw)}" fill="none" stroke="#9fa0a3" stroke-width="2" stroke-dasharray="5 5"/>`;
    events.forEach((event,i)=>{art+=`<circle class="dot" tabindex="0" data-i="${i}" cx="${x(event.lost)}" cy="${y(event.price)}" r="${narrow?6:7}" fill="${event.kind==='cable'?'#7aa7e8':'#dda04f'}"/>`});
    svg.innerHTML=art;
  }
  function showReal(){
    const {short,long,events,first_day}=data.same_day,since=new Date(first_day).toLocaleDateString('en-GB',{month:'long',year:'numeric',timeZone:'UTC'});
    $('realText').textContent=`Since ${since} I found ${short.count+long.count} sudden failures that show in the readings. In ${short.count} of them Denmark lost power it was making or getting. The balancing price was then ${whole.format(short.average)} EUR/MWh above the auction price for the first two hours, on average. In the other ${long.count}, a cable that took power out stopped, and the price was ${whole.format(-long.average)} below.`;
    $('realAfter').textContent=`It is over fast. By the third hour the price is back to normal, probably because other plants have started and traders have bought what was missing. A few bad days pull the average up: in the middle case the price rose ${whole.format(short.middle)}, and in ${Math.round((1-short.over_100)*10)} out of 10 it moved less than 100.`;
    drawReal();let drawn=$('realChart').parentElement.clientWidth<560;
    addEventListener('resize',()=>{const now=$('realChart').parentElement.clientWidth<560;if(now!==drawn){drawn=now;drawReal()}});
    const svg=$('realChart');
    const day=(time,hour)=>new Date(time).toLocaleString('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'short',year:'numeric',...(hour?{hour:'2-digit',minute:'2-digit'}:{})});
    const name=event=>PLACES[event.unit]||event.unit,tip=$('tip');
    const show=event=>{const dot=event.target.closest('.dot');if(!dot){tip.hidden=true;return}
      const row=events[dot.dataset.i],box=svg.parentElement.getBoundingClientRect(),at=dot.getBoundingClientRect();
      tip.textContent=`${name(row)}, ${day(row.time)}. ${whole.format(Math.abs(row.lost))} MW ${row.lost>0?'lost':'could not get out'}, price ${row.price<0?'\u2212':'+'}${whole.format(Math.abs(row.price))} EUR/MWh.`;tip.hidden=false;
      tip.style.left=`${Math.max(0,Math.min(box.width-tip.offsetWidth,at.left-box.left-tip.offsetWidth/2))}px`;tip.style.top=`${at.top-box.top-tip.offsetHeight-8}px`};
    for(const kind of ['pointerover','focusin','click'])svg.addEventListener(kind,show);
    svg.addEventListener('pointerleave',()=>{tip.hidden=true});svg.addEventListener('focusout',()=>{tip.hidden=true});
    $('eventsTitle').textContent=`The ${events.length} failures`;
    $('eventRows').innerHTML=events.map(event=>`<tr><td>${day(event.time,true)}</td><td>${name(event)}</td><td>${minus(event.lost)}</td><td>${minus(event.price)}</td></tr>`).join('');
  }

  const LIMITS={DK2_SV_IMP:'the lines from Sweden to Zealand',DK1_NL_EXP:'the cable to the Netherlands',DK1_EO_EXP:'the lines to Germany',DK2_DK_EXP:'the Great Belt cable towards the west'};
  function showFlow(){
    const flow_=data.flow_based,start=flow_.left[0],belt=flow_.left[16],norway=flow_.left[1];
    $('oneRows').innerHTML=CABLES.filter(cable=>cable.bit!==undefined).map(cable=>{const left=flow_.left[1<<cable.bit],from=cable.area==='DK2'?2:0;return `<tr><td>${cable.name}</td><td>${whole.format(cable.size)}</td><td>${whole.format(start[from]-left[from])}</td><td>${whole.format(start[from+1]-left[from+1])}</td></tr>`}).join('');
    $('flowText').textContent=`The cable to Norway can carry 1,632 MW, but without it western Denmark can only import about ${whole.format(start[0]-norway[0])} MW less. Part of the cable was out of service for much of the year, but even in hours when all of it could run, the loss was about ${whole.format(flow_.norway_whole.lost_import)} MW. Other limits in the grid were reached first. The Great Belt cable is the opposite. It carries 600 MW, and losing it costs about ${whole.format(start[0]-belt[0])} MW of import, because the rest then has to come through lines in Jutland that are close to full.`;
    const often=flow_.full.filter(row=>LIMITS[row.name]).slice(0,3);
    $('fullText').textContent=`The limits that hold Danish trade back most often are ${often.map((row,i)=>`${i===often.length-1?'and ':''}${LIMITS[row.name]} (${Math.round(row.share*100)}% of the time)`).join(', ')}.`;
    $('fullText').style.marginTop='12px';
  }

  let darkArea='DK2';
  function showDark(){
    const hours=Number($('darkHours').value),areas=darkArea==='both'?['DK1','DK2']:[darkArea],demand=areas.reduce((sum,area)=>sum+data.situations.usual[area].demand,0);
    $('darkHoursText').textContent=hours===1?'1 hour':`${hours} hours`;$('darkCost').textContent=money(demand*1000*hours*data.blackout.dkk_per_kwh);
    $('darkText').textContent=`That is ${whole.format(demand)} MW of normal use gone for ${hours===1?'an hour':`${hours} hours`}.`;
  }
  function showPast(){
    const past=data.blackout.event_2003;
    $('darkPast').innerHTML=`It has happened. On 23 September 2003, two failures in Sweden within minutes took down all of eastern Denmark. About 2.4 million people lost power, most of them for around six and a half hours, and <a href="https://ens.dk/media/483/download">about ${past.gwh} GWh was never delivered</a>. At today&#8217;s value that is ${money(past.million_dkk*1e6)}.`;
  }
  function press(group,button){for(const other of group.querySelectorAll('button'))other.setAttribute('aria-pressed',String(other===button))}
  function describe(){
    const time=live&&new Date(live.DK1.measured_at).toLocaleString('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'long',hour:'2-digit',minute:'2-digit'});
    $('momentNote').textContent={now:`What each cable carried at ${time}, Danish time.`,usual:'What each cable carried on average over the past year. Flows go both ways, so averages are small.',calm:'The 5% of hours in the past year when Denmark got the least help from wind and sun.',windy:'The 5% of hours in the past year when wind and sun covered the most.'}[when];
  }
  function choose(name){when=name;press($('moment'),document.querySelector(`[data-when="${name}"]`));describe();update()}

  const get=url=>fetch(url).then(response=>{if(!response.ok)throw new Error(url);return response.json()});
  get('/data/blackouts.json').then(found=>{
    data=found;drawPicks();choose('calm');showReal();showFlow();showDark();showPast();
    const {per_mw,per_mw_range,short}=data.same_day,{DK1,DK2,first_day}=data.days_after,since=DK1.since_flow_based;
    $('howFirst').textContent=`Each megawatt lost added about ${per_mw.toFixed(1)} EUR/MWh (likely ${per_mw_range[0].toFixed(1)} to ${per_mw_range[1].toFixed(1)}). When a way out is lost, the size made no clear difference, so I use the average.`;
    $('howAfter').textContent=`Losing 1,000 MW of production raises the price by about ${DK1.plant.middle.toFixed(0)} EUR/MWh in the west and ${DK2.plant.middle.toFixed(0)} in the east. The hours go back to ${new Date(first_day).getUTCFullYear()}.`;
    $('howFlow').textContent=`With all cables in place, my answer is within ${Math.ceil(data.flow_based.largest_miss_mw)} MW of what JAO publishes in all ${data.flow_based.hours} hours I checked, two hours on every fourth day of the past year. The numbers on this page are the middle of those hours.`;
    $('weakCables').textContent=`Cables are the least certain part of the price in the auction. For western Denmark, 1,000 MW less import raised it by about ${DK1.cable_in.middle.toFixed(0)} EUR/MWh over all the years. Since the flow-based market started it is closer to ${since.middle.toFixed(0)}, and I cannot tell that from nothing (${signed(since.range[0])} to ${signed(since.range[1])}).`;
    const real=data.flow_based.real_days.DK1_DE,room=data.flow_based.left;
    $('weakFlow').textContent=`The flow-based numbers assume that everything else stays the same. In reality Energinet changes other limits too. On ${real.days} days when the limit to Germany moved by 300 MW or more, the largest import followed by only ${Math.round(real.follow*100)}% of it, and my calculation says ${Math.round((room[0][0]-room[8][0])/2500*100)}%.`;
    $('moment').addEventListener('click',event=>{const button=event.target.closest('button');if(button)choose(button.dataset.when)});
    $('darkArea').addEventListener('click',event=>{const button=event.target.closest('button');if(button){darkArea=button.dataset.area;press($('darkArea'),button);showDark()}});
    $('darkHours').addEventListener('input',showDark);
    return Promise.all([get('/api/power-now?area=both'),get('/api/outages').catch(()=>({outages:[]}))]);
  }).then(([both,{outages}])=>{
    live=both;
    for(const outage of outages)if(outage.kind!=='cable')reduced[outage.name==='Sk\u00e6rb\u00e6kv\u00e6rket'?'SKV3':outage.name]=outage.missing_mw;
    document.querySelector('[data-when="now"]').hidden=false;
  }).catch(()=>{if(!data)$('momentNote').textContent='The numbers could not be loaded. Try again later.'});
})();
