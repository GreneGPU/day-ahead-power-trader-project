// The morning note: tomorrow's forecast with its reasons, the last miss, and the paper trading.
(() => {
  const $=id=>document.getElementById(id),whole=new Intl.NumberFormat('en-GB',{maximumFractionDigits:0}),mean=values=>values.reduce((sum,v)=>sum+v,0)/values.length;
  const get=url=>fetch(url).then(response=>{if(!response.ok)throw new Error(url);return response.json()});
  const dayName=(day,options={weekday:'long',day:'numeric',month:'long'})=>new Date(`${day}T00:00Z`).toLocaleDateString('en-GB',{timeZone:'UTC',...options});
  const signed=value=>`${value>0?'+':value<0?'−':''}${Math.abs(value).toFixed(0)}`,round=value=>whole.format(value).replace('-','−');
  const titled=name=>name==='All five'||name==='Five now'?'Five rules together':name.replaceAll(' · ',', ');
  // The five that trade together can be swapped one by one. "All five" stays the first five, "Five now" is the newest five.
  const shortDay=day=>dayName(day,{day:'numeric',month:'long'}),dayBefore=day=>new Date(Date.parse(day)-864e5).toISOString().slice(0,10);
  const swaps=changes=>changes.filter(change=>change.rules),fiveOn=(day,changes)=>(swaps(changes).filter(change=>change.first_day<=day).at(-1)||swaps(changes)[0]).rules;
  const inUseOn=(day,changes)=>{const {strategy}=changes.filter(change=>change.first_day<=day).at(-1)||changes[0],all=swaps(changes);return strategy==='All five'&&all.length>1&&all.at(-1).first_day<=day?'Five now':strategy};
  const titledFive=(name,changes)=>{const all=swaps(changes);return all.length<2||!['All five','Five now'].includes(name)?titled(name):name==='All five'?`Five together, until ${shortDay(dayBefore(all[1].first_day))}`:`Five together, from ${shortDay(all.at(-1).first_day)}`};
  const swapped=(change,changes)=>{const i=swaps(changes).indexOf(change);if(i<1)return null;const then=swaps(changes)[i-1].rules;return [change.rules.filter(rule=>!then.includes(rule)).map(titled),then.filter(rule=>!change.rules.includes(rule)).map(titled)].map(names=>names.length<2?names.join(''):`${names.slice(0,-1).join('; ')} and ${names.at(-1)}`)};
  const million=value=>`${(value/1e6).toFixed(1).replace('-','−')} million`;
  function frame(id,{low,high,step,write,left=44}){
    const canvas=$(id),box=canvas.getBoundingClientRect(),scale=devicePixelRatio||1,c=canvas.getContext('2d'),bottom=box.height-24,top=10;
    canvas.width=Math.round(box.width*scale);canvas.height=Math.round(box.height*scale);c.setTransform(scale,0,0,scale,0,0);
    const y=value=>bottom-(value-low)/(high-low)*(bottom-top);
    c.font='13px "Segoe UI",sans-serif';c.lineWidth=1;c.textAlign='right';
    for(let value=low;value<=high+step/1e3;value+=step){c.strokeStyle=Math.abs(value)<step/1e3?'#4a4f59':'#30333b';c.beginPath();c.moveTo(left,y(value));c.lineTo(box.width,y(value));c.stroke();c.fillStyle='#9fa0a3';c.fillText(write(value),left-8,y(value)+4)}
    c.textAlign='center';return {c,y,left,width:box.width,height:box.height,bottom,top};
  }
  const nice=span=>{const size=10**Math.floor(Math.log10(span/4));return [1,2,5,10].map(k=>k*size).find(step=>span/step<=5)};
  const path=(c,points,colour,width=2,dash=[])=>{c.strokeStyle=colour;c.lineWidth=width;c.lineJoin='round';c.setLineDash(dash);c.beginPath();points.forEach(([x,y])=>c.lineTo(x,y));c.stroke();c.setLineDash([])};
  function drawDay(day,actual){
    const all=[...day.low,...day.high,...(actual||[]),0],step=nice(Math.max(...all)-Math.min(...all)),low=Math.floor(Math.min(...all)/step)*step,high=Math.ceil(Math.max(...all)/step)*step;
    const {c,y,left,width,height}=frame('dayChart',{low,high,step,write:round}),count=day.forecast.length,x=i=>left+i/count*(width-left-2);
    c.fillStyle='rgba(122,167,232,.22)';c.beginPath();day.high.forEach((v,i)=>c.lineTo(x(i),y(v)));for(let i=count-1;i>=0;i--)c.lineTo(x(i),y(day.low[i]));c.fill();
    c.fillStyle='#9fa0a3';for(let i=0;i<count;i+=width<560?24:12)if(i){c.fillText(new Date(Date.parse(day.first_quarter)+i*9e5).toLocaleTimeString('en-GB',{timeZone:'Europe/Copenhagen',hour:'2-digit',minute:'2-digit'}),x(i),height-5)}
    path(c,day.forecast.map((v,i)=>[x(i),y(v)]),'#7aa7e8');if(actual)path(c,actual.map((v,i)=>[x(i),y(v)]),'#f3f3ef');
  }
  function showDay(day,note,result){
    const today=new Date().toLocaleDateString('en-CA',{timeZone:'Europe/Copenhagen'}),hours=[];
    for(let i=0;i<day.forecast.length;i+=4)hours.push(mean(day.forecast.slice(i,i+4)));
    const clock=i=>new Date(Date.parse(day.first_quarter)+i*36e5).toLocaleTimeString('en-GB',{timeZone:'Europe/Copenhagen',hour:'2-digit',minute:'2-digit'}),cheap=hours.indexOf(Math.min(...hours)),dear=hours.indexOf(Math.max(...hours));
    const difference=Math.round(note.average)-Math.round(note.today),before=dayName(new Date(Date.parse(day.day)-864e5).toISOString().slice(0,10),{weekday:'long'});
    $('day-title').textContent=`${dayName(day.day)}${day.day>today?', tomorrow':day.day===today?', today':''}`;
    const versus=(now,then)=>Math.abs(now/then-1)<.1?'about the same as':now/then>=2?`${(now/then).toFixed(1)} times that of`:`${Math.round(Math.abs(now/then-1)*100)}% ${now<then?'less than':'more than'}`,wind=note.wind;
    $('dayText').textContent=`I expect ${round(note.average)} EUR/MWh on average, ${Math.abs(difference)<1?`the same as ${before}`:`${Math.abs(difference)} ${difference<0?'less':'more'} than ${before}`}. The cheapest hour starts at ${clock(cheap)}, at about ${round(hours[cheap])}, and the most expensive at ${clock(dear)}, at about ${round(hours[dear])}. The wind forecast for Denmark is ${versus(wind.tomorrow,wind.today)} ${before} and ${versus(wind.tomorrow,wind.usual)} the past month’s average.${note.free?' Most people are off work, so less power is used.':''}`;
    const effects=Object.entries(note.effects).filter(([name,value])=>name!=='Other'&&Math.abs(value)>=.5).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])),small=Object.entries(note.effects).filter(([name,value])=>name!=='Other'&&Math.abs(value)<.5).reduce((sum,[,v])=>sum+v,0);
    const rest=note.effects.Other+small;if(Math.abs(rest)>=.5)effects.push(['Other',rest]);
    const top=Math.max(1,...effects.map(([,v])=>Math.abs(v)));
    $('effectsTitle').textContent=`What changes from ${before}`;
    $('effects').replaceChildren(...effects.map(([name,value])=>{const item=document.createElement('li'),label=document.createElement('span'),bar=document.createElement('i'),number=document.createElement('strong'),size=Math.abs(value)/top*50;
      label.textContent=name;number.textContent=signed(value);bar.style.setProperty('--l',`${value<0?50-size:50}%`);bar.style.setProperty('--r',`${value<0?50:50-size}%`);bar.style.setProperty('--c',name==='Other'?'#70757f':value<0?'#7aa7e8':'#dda04f');item.append(label,bar,number);return item}));
    $('riskText').textContent=`With a quarter less wind in Denmark than forecast I would expect ${round(note.weaker_wind)} EUR/MWh on average, and with a quarter more, ${round(note.stronger_wind)}. The likely range on the chart runs from ${round(Math.min(...day.low))} to ${round(Math.max(...day.high))} over the day.${note.free?' Holidays are rare in the data, so the model knows them less well.':''}`;
    $('dayActual').hidden=!result;$('dayBody').hidden=false;
    const draw=()=>drawDay(day,result?.actual);draw();addEventListener('resize',draw);
  }
  function showMiss(miss,test){
    const [name,worst]=Object.entries(miss.parts).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))[0],gap=miss.forecast-miss.price,helped=miss.miss-miss.miss_with_both,share=helped/miss.miss;
    const windGap=miss.market_wind/miss.own_wind-1,wind=Math.abs(windGap)<.05?'My wind forecast was close to Energinet’s':`Energinet expected ${Math.round(Math.abs(windGap)*100)}% ${windGap>0?'more':'less'} wind than I did`;
    const verdict=share>.5?`${wind}, and that explains most of it`:share>.1?`${wind}. That explains part of it`:share>-.1?`${wind}, so wind and sun do not explain it`:`${wind}, but using their numbers would have made it worse`;
    const when={night:'at night, before 6:00',morning:'in the morning',afternoon:'in the afternoon',evening:'in the evening, after 18:00'}[name];
    $('missText').textContent=`For ${dayName(miss.day)} I was ${Math.abs(gap)<1?'right on the average':`${round(Math.abs(gap))} EUR/MWh too ${gap>0?'high':'low'} on average`}. The largest miss was ${when}, where I was ${round(Math.abs(worst))} too ${worst>0?'high':'low'}. ${verdict}: with their wind and sun, the miss goes from ${round(miss.miss)} to ${round(miss.miss_with_both)} EUR/MWh.${share<=.5?' The rest comes from something the model does not see, such as demand, prices abroad or cables.':''}`;
    $('missForecast').textContent=round(miss.forecast);$('missPrice').textContent=round(miss.price);$('missSize').textContent=round(miss.miss);$('missFigures').hidden=false;
    const cut=1-test.with_both/test.miss,parts=Object.entries(test.parts).sort((a,b)=>b[1]-a[1]);
    $('missTest').textContent=`Since July 2026 the miss was ${test.miss.toFixed(1)} EUR/MWh on average, and largest in the ${parts[0][0]} (${parts[0][1].toFixed(1)}). With Energinet’s wind and sun it would have been ${test.with_both.toFixed(1)}. ${cut>.05?`So better weather forecasts could remove about ${Math.round(cut*100)}% of it, and the rest is about how the price reacts.`:'So most of the miss is about how the price reacts, not about the weather.'}`;
  }
  // The yearly return on the battery's price: running costs are paid and it holds a little less every year until it is worn out.
  function yearlyReturn(profit,{price_dkk:price,life_years:life,running,fade}){
    const worth=rate=>{let sum=0;for(let year=1;year<=life;year++)sum+=(profit*(1-fade)**(year-1)-running*price)/(1+rate)**year;return sum-price};
    if(worth(0)<=0)return null;let low=0,high=5;for(let i=0;i<60;i++){const middle=(low+high)/2;if(worth(middle)>0)low=middle;else high=middle}return low;
  }
  function profitNeeded(rate,battery){let low=0,high=battery.price_dkk;for(let i=0;i<60;i++){const middle=(low+high)/2;if((yearlyReturn(middle,battery)??0)<rate)low=middle;else high=middle}return high}
  const percent=value=>`${(value*100).toFixed(1).replace('-','−')}%`,inMillions=value=>(value/1e6).toFixed(1).replace('-','−');
  // What the battery must make in a year to do as well as its price in shares in an average year.
  const toMatch=({battery,shares})=>profitNeeded(shares.average,battery);
  function fillMarket(id,strategies,market){
    const {battery,shares}=market,needed=toMatch(market),cell=(text,kind)=>{const td=document.createElement('td');td.textContent=text;if(kind)td.className=kind;return td};
    const rows=strategies.map(({name,profit})=>({name,profit,rate:yearlyReturn(profit,battery)}));
    rows.push({name:`S&P 500, average of ${shares.average_years} years`,profit:needed,rate:shares.average,fact:true});
    $(id).replaceChildren(...rows.sort((a,b)=>(b.rate??-1)-(a.rate??-1)||(b.profit??0)-(a.profit??0)).map(({name,profit,rate,fact})=>{const line=document.createElement('tr');if(fact)line.className='fact';line.append(cell(name),cell(rate==null?'Below 0':percent(rate),rate==null?'less':!fact&&rate>shares.average?'best':''),cell(profit==null?'–':inMillions(profit),profit<0?'less':''));return line}));
    return rows.filter(({rate,fact})=>!fact&&rate>shares.average).length;
  }
  // Every figure is there twice: from trading only, and with the pay for standing in as a reserve.
  let reserves=true;
  const picked=data=>reserves&&data?.with_reserves?{...data,...data.with_reserves}:data;
  const blockHours=['00–04','04–08','08–12','12–16','16–20','20–24'],reserveName={fcr:'frequency reserve',mfrr:'manual reserve'};
  function showReady(data,changes){
    const days=reserves&&data.with_reserves?.ready;$('readyPart').hidden=!days?.length;if(!days?.length)return;
    const short=day=>dayName(day,{weekday:'short',day:'numeric',month:'short'}),all=days.flatMap(day=>day.blocks),held=all.filter(kind=>kind!=='none').length,first=changes.find(change=>change.reserves)?.first_day,paid=days.filter(day=>day.pay),sum=values=>values.reduce((a,b)=>a+b,0);
    const cell=(text,kind)=>{const td=document.createElement('td');td.textContent=text;if(kind)td.className=kind;return td};
    $('readyText').textContent=`In the ${days.length} days below the battery stands ready in ${held} of ${all.length} blocks and is paid ${round(sum(paid.map(day=>sum(day.pay))))} DKK.${first?` From ${shortDay(first)} the offers are saved with the orders. The days before that show what the five in use would have left free.`:''}`;
    $('readyRows').replaceChildren(...[...days].reverse().map(day=>{const row=document.createElement('tr'),name=cell(short(day.day));if(day.live){const small=document.createElement('small');small.textContent='Live';name.append(small)}
      row.append(name,...day.blocks.map((kind,i)=>{const td=cell(kind==='none'?'–':day.pay?round(day.pay[i]):'?',kind==='none'?'':kind);td.title=`${blockHours[i]}: ${kind==='none'?'only trading':reserveName[kind]}`;return td}),cell(day.pay?round(sum(day.pay)):'?'));return row}));
  }
  let drawPaper=null;addEventListener('resize',()=>drawPaper?.());
  function showPaper(data,changes,market){
    showReady(data,changes);data=picked(data);market=picked(market);
    const live=data.live,{traded,together,yesterdays_prices:naive,perfect_forecast:right}=data,dayAt=i=>new Date(Date.parse(data.first)+i*864e5).toISOString().slice(0,10);
    const begun=changes.filter(change=>change.first_day<=data.last),following=(begun.at(-1)||changes[0]).strategy,inUse=inUseOn(data.last,changes),next=changes.at(-1);
    const short=day=>dayName(day,{day:'numeric',month:'long'}),best=Math.max(...data.book),bestDay=dayAt(data.book.indexOf(best));
    const result=value=>`${value<0?'a loss':'a profit'} of ${million(Math.abs(value))}`;
    const named=name=>name==='All five'?'five rules together':`the rule “${titled(name)}”`;
    const needed=market&&toMatch(market),reserveStart=changes.find(change=>change.reserves)?.first_day;
    $('paperText').textContent=`The trader here is a battery. It buys power when the model expects it to be cheap, and sells when it expects it to be expensive. It follows ${named(following)}${next.first_day>data.last&&next.strategy!==following?`, and from ${short(next.first_day)} ${named(next.strategy)}`:''}. From ${short(data.first)} to ${short(data.last)} the result is ${result(traded.total)} DKK${traded.reserve?`, and ${million(traded.reserve)} of that is pay for standing in as a reserve`:''}. The best single day, ${short(bestDay)}, gave ${million(best)} of it. With yesterday’s prices as the forecast the result would have been ${million(naive.total)}, and with a perfect forecast ${million(right.total)}.`;
    $('paperDays').textContent=`From ${short(data.live_from)} the orders are saved before each auction. The days before that were worked out afterwards, from forecasts that had not seen the prices.${reserves&&reserveStart?` The battery also offers itself as a reserve from ${short(reserveStart)}, so live days before that have no such pay.`:''}`;
    $('sharesReserves').textContent=reserves&&traded.reserve!=null?'Pay for standing in as a reserve is counted, as if every bid had been accepted.':'Only “Best plan plus reserves” counts pay for standing in as a reserve.';$('reserveHead').hidden=traded.reserve==null;
    $('sharesPart').hidden=!market;$('sharesKey').hidden=!market;
    if(market){
      const {battery,shares}=market,days=data.book.length,now=data.now?'Five now':'All five',made=traded.total/days*365,mark=name=>`${titledFive(name,changes)}${name===inUse?' (in use)':''}`;
      const [best]=Object.entries(market.profit_a_year).filter(([name])=>name!=='All five'&&name!=='Five now').sort((a,b)=>b[1]-a[1]),rate=yearlyReturn(market.profit_a_year[now],battery);
      fillMarket('sharesRows',[...new Set([now,'All five',best[0]])].map(name=>({name:name===best[0]?`Best rule alone: ${titled(name)}`:mark(name),profit:market.profit_a_year[name]})),market);
      $('sharesDays').textContent=`Since ${dayName(market.profit_from,{day:'numeric',month:'long',year:'numeric'})}`;
      $('sharesText').textContent=`A battery like this costs about ${Math.round(battery.price_dkk/1e6)} million DKK. The same money in the S&P 500 has grown ${percent(shares.average)} a year on average over ${shares.average_years} years, with dividends. Since ${short(market.profit_from)}, the five rules would have returned ${rate==null?'less than nothing':percent(rate)} a year. The battery has made ${made>needed?'more':'less'} than an average year in shares: ${million(traded.total)} against ${million(needed/365*days)}.`;
    }
    const figure=(id,label,value)=>{$(`${id}Name`).textContent=label;const strong=$(id);strong.textContent=`${round(value)} DKK`;strong.className=value<0?'less':''};
    figure('lastDay',`Last day, ${short(data.last)}`,traded.last_day);figure('lastWeek',live.days<7?`Last 7 days, ${live.days} of them live`:'Last 7 days',traded.last_week);
    figure('allTime',`All time, since ${short(data.first)}`,traded.total);figure('live',`Live, since ${short(data.live_from)}`,live.total);$('paperFigures').hidden=false;
    const cell=(text,kind)=>{const td=document.createElement('td');td.textContent=text;if(kind)td.className=kind;return td};
    // The five that trade together today, and what is about to change.
    const today=new Date().toLocaleDateString('en-CA',{timeZone:'Europe/Copenhagen'}),five=fiveOn(today,changes),coming=swaps(changes).at(-1),item=(name,when)=>{const li=document.createElement('li');li.textContent=titled(name);if(when){const small=document.createElement('small');small.textContent=when;li.append(small)}return li};
    const waiting=coming.first_day>today;
    $('fiveTitle').textContent=waiting?`The five in use from ${short(coming.first_day)}`:'The five in use now';
    $('five').replaceChildren(...(waiting?coming.rules:five).map(name=>item(name)));
    const rules=Object.entries(data.rules),member=([name])=>five.includes(name);
    $('ruleRows').replaceChildren(...[...(data.now?[['Five now',data.now]]:[]),['All five',together],...rules.filter(member),...rules.filter(rule=>!member(rule))].map(([name,r])=>{const row=document.createElement('tr'),money=value=>cell(round(value),value<0?'less':'');row.append(cell(`${titledFive(name,changes)}${name===inUse?' (in use)':''}`),money(r.last_day),money(r.last_week),money(r.total),...(r.reserve==null?[]:[cell(round(r.reserve))]),cell(round(r.per_day),r.per_day<0?'less':''),cell(String(r.losing_days)),cell(round(r.largest_drop)));return row}));
    // Each change counts from its first day until the next one begins. The newest is on top.
    const at=day=>Math.round((Date.parse(day)-Date.parse(data.first))/864e5);
    $('changeRows').replaceChildren(...changes.map((change,i)=>{const row=document.createElement('tr'),results=data.book.slice(at(change.first_day),changes[i+1]?at(changes[i+1].first_day):undefined),total=results.reduce((a,b)=>a+b,0),waiting=change.first_day>data.last&&!(changes[i+1]?.first_day<=change.first_day);
      row.append(cell(short(change.first_day)),cell(titled(change.strategy),'words'),cell(results.length?String(results.length):'–',results.length?'days':''),cell(results.length?round(total):waiting?'Not started':'Never used',results.length?total<0?'sum less':'sum':''),cell([swapped(change,changes)&&`${swapped(change,changes)[0]} ${swapped(change,changes)[0].includes(' and ')?'replace':'replaces'} ${swapped(change,changes)[1]}.`,change.note].filter(Boolean).join(' ')||'–','words'));return row}).filter((row,i)=>!changes[i].earlier).reverse());
    const sum=values=>{let total=0;return [0,...values.map(v=>total+=v)]},book=sum(data.book),other=sum(data.naive),start=Date.parse(data.first),split=Math.round((Date.parse(data.live_from)-start)/864e5);
    // The profit counts from the first day, but the graph begins in November, at what each line had reached by then.
    const begin=Math.max(0,at('2026-11-01')),end=book.length-1,rate=needed/365;
    $('paperSince').textContent=`Million DKK, counted from ${short(data.first)}.`;
    const draw=()=>{const all=[...book.slice(begin),...other.slice(begin),...(needed?[rate*begin,rate*end]:[])],step=nice(Math.max(...all)-Math.min(...all)),low=Math.floor(Math.min(...all)/step+.1)*step,high=Math.ceil(Math.max(...all)/step)*step;
      const {c,y,left,width,height}=frame('paperChart',{low,high,step,write:v=>(v/1e6).toFixed(step<1e6?1:0).replace('-','−')}),x=i=>left+(i-begin)/(end-begin)*(width-left-4);
      c.fillStyle='#9fa0a3';let free=left;const first=new Date(start+begin*864e5);for(let m=0;;m++){const at=Date.UTC(first.getUTCFullYear(),first.getUTCMonth()+m,1),i=(at-start)/864e5;if(i>=end)break;const label=new Date(at).toLocaleDateString('en-GB',{timeZone:'UTC',month:'short'}),half=c.measureText(label).width/2;if(x(i)-half>=free-half&&x(i)+half<width){c.textAlign=i>begin?'center':'left';c.fillText(label,x(i),height-5);free=x(i)+half+24}}
      if(needed)path(c,[[x(begin),y(rate*begin)],[x(end),y(rate*end)]],'#b79be0',1.5,[5,4]);
      path(c,other.slice(begin).map((v,i)=>[x(begin+i),y(v)]),'#dda04f',1.5,[5,4]);path(c,book.slice(begin,split+1).map((v,i)=>[x(begin+i),y(v)]),'#9fa0a3');
      if(book.length>split+1){path(c,book.slice(split).map((v,i)=>[x(split+i),y(v)]),'#5fbf88',2.5);c.fillStyle='#5fbf88';c.beginPath();c.arc(x(book.length-1),y(book.at(-1)),3.5,0,7);c.fill()}};
    draw();drawPaper=draw;
  }
  // Opened from the paper trading part: every strategy since January, next to what the market was like.
  function showCompare(data,changes,market){
    data=picked(data);market=picked(market);const chosenBefore=$('compareWith').value;
    const names=Object.keys(data.daily),short=day=>dayName(day,{day:'numeric',month:'long'}),full=day=>dayName(day,{day:'numeric',month:'long',year:'numeric'}),years=data.first.slice(0,4)===data.last.slice(0,4)?{}:{year:'numeric'};
    const inUse=inUseOn(data.last,changes),every=data.kinds[0].profit,ranked=[...names].sort((a,b)=>every[b]-every[a]);
    const cell=(text,kind,tag='td')=>{const item=document.createElement(tag);item.textContent=text;if(kind)item.className=kind;return item},row=cells=>{const line=document.createElement('tr');line.append(...cells);return line};
    const recent=data.kinds.slice(1).filter(kind=>kind.recent).sort((a,b)=>b.recent-a.recent),level=(now,usual)=>now>usual*1.15?'above':now<usual*.85?'below':'close to';
    $('compareText').textContent=`All ${names.filter(name=>name!=='All five'&&name!=='Five now').length} strategies, and five of them together, each with the same battery and the daily model’s forecasts, from ${full(data.first)} to ${full(data.last)}. In the last 7 days the price was ${data.week.price} EUR/MWh on average, ${level(data.week.price,data.usual.price)} the usual ${data.usual.price}. It moved ${data.week.swing} within a day, ${level(data.week.swing,data.usual.swing)} the usual ${data.usual.swing}.${recent.length?` Of those 7 days, ${recent.slice(0,3).map(kind=>`${kind.recent} had ${kind.name.toLowerCase()}`).join(', ')}.`:''}`;
    // Would the same money have done better in shares?
    const needed=market&&toMatch(market);$('marketPart').hidden=!market;$('neededKey').hidden=!market;
    if(market){
      const beat=fillMarket('marketRows',names.map(name=>({name:`${titledFive(name,changes)}${name===inUse?' (in use)':''}`,profit:data.daily[name].reduce((a,b)=>a+b,0)/data.daily[name].length*365})),market);
      $('marketText').textContent=`To match the average year of the S&P 500, the battery must make about ${inMillions(needed)} million DKK in its first year. ${beat} of the ${names.length} strategies did.`;
    }
    // One table: a column for each kind of market or month, a row for each strategy. A press on a column sorts by it.
    const table=(id,columns,facts,sorted)=>{
      const best=columns.map(column=>Math.max(...names.map(name=>column.profit[name]??-Infinity)));
      const draw=chosen=>{
        $(`${id}Head`).replaceChildren(row([cell('Strategy','','th'),...columns.map((column,i)=>{const head=cell('','','th'),button=document.createElement('button');button.type='button';button.textContent=column.name;button.addEventListener('click',()=>{draw(i);$(`${id}Head`).querySelectorAll('button')[i].focus()});head.append(button);if(i===chosen)head.setAttribute('aria-sort','descending');if(column.means){const note=document.createElement('small');note.textContent=column.means;head.append(note)}return head})]));
        $(`${id}Rows`).replaceChildren(...facts.map(([name,key])=>{const line=row([cell(name),...columns.map(column=>cell(round(column[key])))]);line.className='fact';return line}),
          ...[...names].sort((a,b)=>(columns[chosen].profit[b]??-Infinity)-(columns[chosen].profit[a]??-Infinity)).map(name=>row([cell(`${titledFive(name,changes)}${name===inUse?' (in use)':''}`),...columns.map((column,i)=>{const value=column.profit[name];return cell(value==null?'–':round(value/1e3),value<0?'less':value===best[i]?'best':'')})])));
      };draw(sorted)};
    table('kind',data.kinds,[['Days','days'],['Of the last 7 days','recent']],0);
    const months=data.months.map(m=>({...m,name:dayName(`${m.month}-01`,{month:'short',...years})})).reverse();
    table('month',months,[['Price','price'],['Swing','swing'],['Highest price','top'],['Out of service, MW','out'],['Failures','failures']],0);
    $('compareLimits').textContent=`The first 12 rules’ limits were set on prices up to March and the model was chosen on prices up to June, so only the days from ${short(data.unseen_from)} are a fair test. Six more were added on 28 December. Their limits come from January to June, but they were picked from about 100 versions by their results on all the days, so their results look a little better than they should. A few extreme days can decide an average, and what worked in a kind of market before may not do so again.`;
    const pick=$('compareWith');pick.replaceChildren(...ranked.filter(name=>name!==inUse).map(name=>new Option(titledFive(name,changes),name)));if(names.includes(chosenBefore)&&chosenBefore!==inUse)pick.value=chosenBefore;
    const lines=Object.fromEntries(names.map(name=>{let total=0;return [name,[0,...data.daily[name].map(v=>total+=v)]]})),start=Date.parse(data.first);
    const draw=()=>{const all=[...Object.values(lines).flat(),...(needed?[needed/365*lines[inUse].length]:[])],step=nice(Math.max(...all)-Math.min(...all)),low=Math.floor(Math.min(...all)/step)*step,high=Math.ceil(Math.max(...all)/step)*step;
      const {c,y,left,width,height}=frame('compareChart',{low,high,step,write:v=>round(v/1e6)}),count=lines[inUse].length-1,x=i=>left+i/count*(width-left-4),line=(name,colour,size)=>path(c,lines[name].map((v,j)=>[x(j),y(v)]),colour,size);
      c.fillStyle='#9fa0a3';for(let m=0;;m+=width<560?3:1){const at=(Date.UTC(new Date(start).getUTCFullYear(),m,1)-start)/864e5;if(at>=count-8)break;c.textAlign=m?'center':'left';c.fillText(new Date(start+at*864e5).toLocaleDateString('en-GB',{timeZone:'UTC',month:'short'}),x(at),height-5)}
      names.forEach(name=>line(name,'#4a4f59',1));line(inUse,'#f3f3ef',2);line(pick.value,'#7aa7e8',2.4);if(needed){path(c,[[x(0),y(0)],[x(count),y(needed/365*count)]],'#b79be0',1.5,[5,4])}};
    $('compareInUse').textContent=`${titledFive(inUse,changes)} (in use)`;pick.onchange=draw;return draw;
  }
  const above=[];  // the parts higher up the page, which move this one down when they load
  const compare=$('compare');let drawCompare=null,redoCompare=null,redoPaper=null;
  document.querySelectorAll('[data-reserves]').forEach(button=>button.addEventListener('click',()=>{
    reserves=button.dataset.reserves==='on';
    document.querySelectorAll('[data-reserves]').forEach(other=>other.setAttribute('aria-pressed',String(other===button)));
    redoPaper?.();redoCompare?.();
  }));
  compare.addEventListener('toggle',()=>{
    if(!compare.open)return;if(drawCompare){drawCompare();return}
    $('compareText').textContent='Loading…';
    Promise.all([get('/data/paper/history.json'),get('/data/paper/strategy.json'),get('/data/paper/market.json').catch(()=>null)]).then(([data,{changes},market])=>{redoCompare=()=>{drawCompare=showCompare(data,changes,market);if(compare.open)drawCompare()};redoCompare();if(location.hash==='#compare')Promise.all(above).then(()=>compare.scrollIntoView())}).catch(()=>{$('compareText').textContent='The figures could not be loaded.'});
  });
  addEventListener('resize',()=>{if(compare.open&&drawCompare)drawCompare()});
  if(location.hash==='#compare')compare.open=true;
  function showOptions(data,quote){
    const cell=(text,kind)=>{const td=document.createElement('td');td.textContent=text;if(kind)td.className=kind;return td},fill=(id,rows)=>$(id).replaceChildren(...rows.map(cells=>{const row=document.createElement('tr');row.append(...cells);return row}));
    const one=value=>value.toFixed(1),when={Cap:`the price is above ${quote.strike}`,Floor:`the price is below ${quote.strike}`,Straddle:`the price is far from ${quote.strike}, either way`,'Cable to Germany':'power costs more in Germany','Cable from Germany':'power costs less in Germany'};
    $('optionsDay').textContent=`For ${dayName(quote.day)}`;
    fill('quoteRows',Object.entries(quote.contracts).map(([name,c])=>[cell(name),cell(one(c.value)),cell(one(c.price)),cell(c.trade>0?'Buy':c.trade<0?'Sell':'None'),cell(when[name],'words')]));
    const rows=Object.entries(data.contracts),short=day=>dayName(day,{day:'numeric',month:'long'}),better=rows.filter(([,c])=>c.total>c.always_sell).map(([name])=>name.toLowerCase().replace('germany','Germany')),closer=rows.filter(([,c])=>c.value_miss<c.price_miss).length;
    const list=names=>names.length<2?names.join(''):`${names.slice(0,-1).join(', ')} and ${names.at(-1)}`,cap=data.contracts.Cap;
    $('optionsText').textContent=`From ${short(data.first)} to ${short(data.last)} the model’s value was closer to what the option paid than the seller’s price for ${closer===rows.length?'all five':`${closer} of the five`}. For a cap it was off by ${one(cap.value_miss)} EUR/MWh a day on average, against ${one(cap.price_miss)}. The seller charges too much on average, so selling every day makes money without any model. ${better.length?`The model beats that for the ${list(better)}${better.length<rows.length?', but not for the rest':''}.`:'The model does not beat that.'} From ${short(data.live_from)} the trades are saved before the auction. The days before that were worked out afterwards.`;
    fill('optionRows',rows.map(([name,c])=>[cell(name),cell(one(c.average_paid)),cell(one(c.average_value)),cell(one(c.average_price)),cell(round(c.total),c.total<0?'less':''),cell(round(c.always_sell),c.always_sell<0?'less':'')]));
  }
  get('/data/options/summary.json').then(async data=>showOptions(data,await get(`/data/options/${data.latest}.json`))).catch(()=>{$('optionsText').textContent='The figures could not be loaded.'});
  const misses=get('/data/notes/misses.json');
  above.push(misses.then(async({latest_note:latest})=>{
    if(!latest){$('dayText').textContent='The first note is written tomorrow morning.';return}
    const [day,note,score]=await Promise.all([get(`/data/daily/${latest}.json`),get(`/data/notes/${latest}.json`),get('/data/daily/score.json')]);
    showDay(day,note,score.days.find(row=>row.day===latest));
  }).catch(()=>{$('dayText').textContent='The note could not be loaded. Reload the page to try again.'}));
  above.push(Promise.all([misses,get('/data/notes/test.json')]).then(([{days},test])=>{if(days.length)showMiss(days.at(-1),test)}).catch(()=>{$('missText').textContent='The figures could not be loaded.'}));
  above.push(Promise.all([get('/data/paper/summary.json'),get('/data/paper/strategy.json'),get('/data/paper/market.json').catch(()=>null)]).then(([data,{changes},market])=>{$('reserveSwitch').hidden=!data.with_reserves;redoPaper=()=>showPaper(data,changes,market);redoPaper()}).catch(()=>{$('paperText').textContent='The figures could not be loaded.'}));
})();
