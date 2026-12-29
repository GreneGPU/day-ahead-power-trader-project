(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const number = id => Number(el(id).value);
  // Decimals only where they carry information: none from 1,000 up.
  const format = value => value == null ? '—' : Number(value).toLocaleString('en-GB', {maximumFractionDigits: Math.abs(value) >= 1000 ? 0 : 2});
  const fields = ['labFormula','labName','labSignal','labForecast','labLookback','labDirection','labLower','labUpper','labSizing','labOuterLower','labOuterUpper','labMaxSize','labEvaluation','labSetup','labCapacity','labPower','labEfficiency','labChargeFee','labSellFee','labCapital','labPosition','labCost','labLoss'];
  let replayCursor = 0, replayTimer = null, runSerial = 0;
  // While playing, the replay position is fractional (replayFloat) so the chart glides; replayCursor is its whole part.
  let replayFloat = 0, lastHeavyRender = 0;
  const axis = {key:'', price:null, signal:null};
  const triedRules = new Set();
  const runs = [], runColors = ['#7aa7e8','#e58b57','#4fc0b0','#d884b8','#a3a6ab'];
  const chartFont = '13px "Segoe UI",-apple-system,Arial,sans-serif';
  const dayLabel = new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Copenhagen',weekday:'short',day:'numeric'});
  // Strategy library. Thresholds sit near the 20th/80th percentiles of each signal in the saved DK1 data.
  // buy_low: long when signal <= lower, short when signal >= upper; buy_high is the mirror image.
  // Loaded from /strategy-presets.json at start-up; the benchmark comparison runs the same file as fixed rules.
  const presets = [];
  const shownName=name=>name.replaceAll(' · ',', ');
  // The rules offered first; the rest open with "Show all".
  const featured=['Cheapest 20% / priciest 20%','Best plan for the forecast','Best plan plus reserves','Forecast momentum','Two rounds a day','Night long, evening short','Wind fade','Power vs gas','Residual demand'];
  let showAll=false;
  const reserveRule=()=>el('labSignal').value==='formula'&&/\bbest_plan_reserves\b/.test(el('labFormula').value);
  function buildLibrary() {
    const list=el('strategyLibrary'), order=[...featured,...presets.map(p=>p.name).filter(name=>!featured.includes(name))];
    list.replaceChildren(...order.map((name,position)=>{
      const i=presets.findIndex(p=>p.name===name), p=presets[i], option=document.createElement('button'), note=document.createElement('small');
      option.type='button';option.className='rule-option';option.dataset.preset=String(i);option.hidden=position>=featured.length;
      note.textContent=p.desc;option.append(shownName(p.name),note);option.addEventListener('click',()=>applyPreset(p));
      return option;
    }));
    const more=document.createElement('button');more.type='button';more.className='rules-more';more.textContent='Show all rules';
    more.addEventListener('click',()=>{showAll=true;more.remove();updateFields();});
    list.append(more);
  }
  function matchesPreset(p) {
    const signal=p.signal||'formula';
    return el('labSignal').value===signal && (signal!=='formula'||el('labFormula').value.trim()===p.formula)
      && (signal!=='forecast_change'||number('labLookback')===p.lookback)
      && el('labDirection').value===p.direction && number('labLower')===p.lower && number('labUpper')===p.upper
      && el('labForecast').value===(p.forecast||'Prediction')
      && el('labSizing').value===(p.sizing||'fixed')
      && (!p.sizing||(number('labOuterLower')===p.outerLower&&number('labOuterUpper')===p.outerUpper&&number('labMaxSize')===p.maxSize));
  }
  function applyPreset(p) {
    if(busy||readingFile)return;
    el('labSignal').value=p.signal||'formula';
    if(p.formula)el('labFormula').value=p.formula;
    if(p.lookback)el('labLookback').value=p.lookback;
    el('labName').value=p.name; el('labDirection').value=p.direction; el('labLower').value=p.lower; el('labUpper').value=p.upper;
    el('labSizing').value=p.sizing||'fixed';
    el('labForecast').value=p.forecast||'Prediction';
    if(p.reserves)el('labReserves').checked=true;
    if(p.sizing){el('labOuterLower').value=p.outerLower;el('labOuterUpper').value=p.outerUpper;el('labMaxSize').value=p.maxSize;}
    updateFields(); dirty(); el('labForm').requestSubmit();
  }
  function compact(value) {return value==null||!Number.isFinite(value)?'—':Number(value).toLocaleString('en-GB',{maximumFractionDigits:Math.abs(value)>=100?0:2});}
  // Every new run replays by itself once the chart is on screen. Until then, and for visitors who prefer
  // reduced motion, the finished test is shown.
  const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let chartVisible=false, replayWaiting=false;
  function playWhenVisible() {
    replayWaiting=!still;
    if(replayWaiting&&chartVisible)startReplay();
  }
  new IntersectionObserver(entries=>{
    chartVisible=entries.at(-1).isIntersecting;
    if(chartVisible&&replayWaiting)startReplay();
  },{rootMargin:'0px 0px -10% 0px'}).observe(el('signalCanvas'));
  // Skip to the end is there until the replay is. Keyboard focus moves on to the position bar when it goes away.
  function replayButtons() {
    const end=el('replayEnd'), focused=end.matches(':focus-visible');
    end.hidden=!result||(!replayTimer&&replayCursor===result.intervals.length);
    if(focused&&end.hidden)el('replayCursor').focus();
  }
  function pauseReplay() {
    replayWaiting=false;
    if(replayTimer&&result)replayCursor=Math.min(result.intervals.length,Math.max(replayCursor,Math.floor(replayFloat)));
    cancelAnimationFrame(replayTimer);replayTimer=null;replayButtons();
  }
  function addRun(data) {pauseReplay();insertRun(data);}
  // Add a run to the comparison and book. Runs on other timestamps or another setup start a new comparison;
  // the same rule run again replaces its earlier copy, so it is never counted twice. With ``slot`` the run
  // replaces that book slot; with makeCurrent false the replay keeps showing the current run.
  function insertRun(data,{makeCurrent=true,slot=null}={}) {
    const signature=(data.trading_setup||'')+'|'+(data.settings.reserves?'reserves':'')+'|'+data.intervals.map(row=>row.HourUTC).join('|');
    if(runs.length && runs[0].signature!==signature) runs.length=0;
    data.runId=String(++runSerial); data.signature=signature;
    data.ruleKey=ruleKey(data.request);
    triedRules.add(data.ruleKey);
    const duplicate=runs.findIndex(run=>run.ruleKey===data.ruleKey);
    if(slot!=null&&slot<runs.length){
      if(duplicate>=0&&duplicate!==slot)return false;
      runs[slot]=data;
    }else{
      if(duplicate>=0)runs.splice(duplicate,1);
      runs.push(data);if(runs.length>5)runs.shift();
    }
    if(makeCurrent){result=data;replayCursor=data.intervals.length;}
    else if(!result||!runs.includes(result))result=data;
    return true;
  }
  // A rule's identity is everything in its request except the display name.
  function ruleKey(request) {const {name,...rule}=request||{};return JSON.stringify(rule);}
  function positionName(value) {return value>0?'Bought':value<0?'Sold':'None';}
  const isBattery=run=>run?.trading_setup==='battery', isReserve=run=>Boolean(run?.settings?.reserves);
  const reserveNames={fcr:'Frequency',mfrr:'Manual'}, reserveColors={fcr:'#b79be0',mfrr:'#4fc0b0'};
  const reservePay=rows=>rows.reduce((total,row)=>total+(row.Reserve_Pay||0),0);
  // +1 buys (long / charge), -1 sells (short / discharge), 0 flat or idle.
  function direction(row) {return row?.Position!==undefined?Math.sign(row.Position):row?.Action==='charge'?1:row?.Action==='discharge'?-1:0;}
  // Chart and reading times are Danish local time.
  const clock=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
  const dateOnly=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Copenhagen',day:'numeric',month:'long'});
  function renderReplay() {
    el('replayCursor').max=result.intervals.length;el('replayCursor').value=replayCursor;replayButtons();
    const row=result.intervals[replayCursor-1], battery=isBattery(result), dir=direction(row), profit=row?.Cumulative_Cashflow||0;
    el('replayTime').textContent=clock.format(new Date((row||result.intervals[0]).HourUTC));
    el('replayPrice').textContent=row?compact(row.Actual_Price):'—';
    el('replayPositionLabel').textContent=battery?'Battery':'Position';
    el('replayPosition').textContent=battery?`${dir>0?'Charging':dir<0?'Selling':'Idle'}, ${format(Math.round(row?.State_Of_Charge_MWh||0))} MWh`
      :dir?`${positionName(dir)} ${format(Math.abs(row.Position_MWh))} MWh`:'None';
    el('replayPosition').className=dir>0?'positive':dir<0?'negative':'';
    el('replayReserveItem').hidden=!isReserve(result);
    if(isReserve(result)){
      el('replayReserve').textContent=reserveNames[row?.Reserve]?`${reserveNames[row.Reserve]}, ${format(result.summary.reserve_mw)} MW`:'None';
      el('replayReservePay').textContent=`${format(Math.round(reservePay(result.intervals.slice(0,replayCursor))))} DKK so far`;
    }
    el('replayNetCashflow').textContent=format(Math.round(profit));
    el('replayNetCashflow').className=profit>0?'positive':profit<0?'negative':'';
  }
  const caveats={
    trader:'These are paper profits, useful for comparing rules and not as expected returns. All prices for a day are set in one auction the day before, so nobody could buy at 10:00 and sell at 10:15 at these prices.',
    battery:'A battery could trade at these prices by bidding in the auction the day before. Grid and trading fees are included, but not what the battery costs or how it wears.',
    reserves:' Pay for standing in as a reserve would be lower in reality, because not every bid is accepted and a large one lowers the price.'};
  // One sentence with the result of the whole test, so nobody has to wait for the replay.
  function outcome(run) {
    const days=dailyPnl(run), total=Math.round(run.intervals.at(-1).Cumulative_Cashflow), down=days.filter(value=>value<0).length;
    const from=dateOnly.format(new Date(run.intervals[0].HourUTC)), to=dateOnly.format(new Date(run.intervals.at(-1).HourUTC));
    const extra=isReserve(run)?Math.round(reservePay(run.intervals)):0, blocks=isReserve(run)?run.intervals.filter(row=>row.Reserve!=='none').length/16:0;
    const ready=!isReserve(run)?'':blocks?` ${format(extra)} DKK of the income is pay for standing ready as a reserve, in ${format(Math.round(blocks))} blocks of four hours.`:' Its trades never left room to stand in as a reserve.';
    return `From ${from} to ${to} ${isBattery(run)?'the battery':'this rule'} would have ${total<0?'lost':'made'} ${format(Math.abs(total))} DKK on paper, `
      +(down?`losing money on ${down} of ${days.length} days.`:`with no losing days in ${days.length}.`)+ready;
  }
  // How the same ready-made rule has done up to now, on the simpler daily model. Only with the settings the lab opens
  // with, because the daily job works it out for those.
  let since = null;
  function showSince() {
    const note=el('labSince'), r=result?.request, standard=id=>Number(el(id).defaultValue), near=(a,b)=>Math.abs(a-b)<1e-9;
    note.hidden=true;
    if(!since||!r)return;
    const battery=r.trading_setup==='battery', b=r.battery, efficiency=battery&&b.charge_efficiency*b.discharge_efficiency*100;
    if(battery?!(b.capacity_mwh===standard('labCapacity')&&b.power_mw===standard('labPower')&&near(efficiency,standard('labEfficiency'))&&b.charge_fee_per_mwh===standard('labChargeFee')&&b.discharge_fee_per_mwh===standard('labSellFee'))
      :!(r.prop.position_size_mwh===standard('labPosition')&&r.prop.transaction_cost_dkk_per_mwh===standard('labCost')&&!r.prop.max_daily_loss_dkk))return;
    const preset=presets.find(p=>r.signal===(p.signal||'formula')&&(r.signal!=='formula'||r.formula.trim()===p.formula)&&(r.signal!=='forecast_change'||r.lookback===p.lookback)
      &&r.direction===p.direction&&r.lower===p.lower&&r.upper===p.upper&&r.forecast_col===(p.forecast||'Prediction')&&r.sizing===(battery?'fixed':p.sizing||'fixed')
      &&(r.sizing==='fixed'||(r.outer_lower===p.outerLower&&r.outer_upper===p.outerUpper&&r.max_multiplier===p.maxSize)));
    const found=since[battery?'battery':'prop'];
    if(!preset||!found)return;
    const day=value=>dateOnly.format(new Date(`${value}T12:00Z`)), all=found.rules[preset.name],own=r.reserves?all?.with_reserves:all;
    if(own&&own.total!=null)note.textContent=`And up to now: from ${day(since.first)} to ${day(found.last)} it would have ${own.total<0?'lost':'made'} ${format(Math.abs(own.total))} DKK, losing money on ${own.losing_days} of ${found.days} days.${r.reserves?` ${format(own.reserve)} DKK of the income is pay as a reserve.`:''} That uses the simpler model behind the daily forecast, so the two results are not directly comparable.${preset.forecast?' Here the rule compares that model’s quarter-hours with its own hourly average.':/demand/.test(preset.formula||'')?' It has no demand forecast, so demand is taken from the same hour three and four weeks earlier.':''}`;
    else return;
    note.hidden=false;
  }
  fetch('/data/paper/lab.json').then(response=>response.ok?response.json():null).then(data=>{since=data;showSince();}).catch(()=>{});
  // Chart windows double as reporting periods: rolling 24 hours, 7 days, or the whole test, ending at the replay time.
  const chartWindows=[['96','the last 24 hours'],['672','the last 7 days'],['all','the whole test']];
  function spanOf(key) {return key==='all'?Infinity:Number(key);}
  let records = null, result = null, busy = false, readingFile = false;
  function status(text, error = false) {
    el('labStatus').textContent = text; el('labStatus').className = error ? 'error' : '';
    if (error) el('labOutcome').textContent = text;  // the settings may be closed
  }
  function dirty() {
    pauseReplay();
    if (!result) return;
    el('labResults').classList.add('stale'); el('labExport').disabled = true;
    status('Press “Test this rule” to see the result.');
  }
  // The benchmarks open in the setup last used here: remembered on this device and carried in the links.
  function rememberSetup(setup) {
    try{localStorage.setItem('power-trader-setup',setup);}catch{}
    document.querySelectorAll('a[href^="/benchmarks.html"]').forEach(link=>{link.href=`/benchmarks.html?setup=${setup}`;});
  }
  function updateFields() {
    const csv = el('labSignal').value === 'csv', change = el('labSignal').value === 'forecast_change';
    const prop = el('labSetup').value === 'prop';
    rememberSetup(el('labSetup').value);
    if (!prop) el('labSizing').value = 'fixed';
    el('labReserveRow').hidden = prop; el('labReserves').disabled = busy;
    el('labSizing').disabled = busy || !prop;
    document.querySelectorAll('[data-setup]').forEach(button => {button.setAttribute('aria-pressed', String(button.dataset.setup === el('labSetup').value)); button.disabled = busy;});
    el('strategyLibrary').querySelectorAll('[data-preset]').forEach(card => {
      const sizingOnly = Boolean(presets[Number(card.dataset.preset)].sizing);
      card.disabled = !prop && sizingOnly;
      card.hidden = (prop && Boolean(presets[Number(card.dataset.preset)].reserves)) || !(showAll || featured.includes(presets[Number(card.dataset.preset)].name));
      card.title = !prop && sizingOnly ? 'Only for the trader: a battery has a fixed size' : '';
    });
    const formula = el('labSignal').value === 'formula';
    el('labFormulaFields').hidden = !formula; el('labFormulaExtras').hidden = !formula;
    el('labCsvFields').hidden = !csv; el('labForecastFields').hidden = csv;
    el('labLookbackFields').hidden = !change;
    el('labBatteryFields').hidden = prop; el('labPropFields').hidden = !prop;
    el('labSizingFields').hidden = el('labSizing').value === 'fixed';
    for (const id of ['labBatteryFields','labPropFields','labForecastFields','labLookbackFields','labCsvFields','labFormulaFields','labFormulaExtras','labSizingFields']) {
      el(id).querySelectorAll('input,select,textarea,button').forEach(input => { input.disabled = busy || el(id).hidden; });
    }
    el('strategyLibrary').querySelectorAll('[data-preset]').forEach(card => card.setAttribute('aria-pressed', String(matchesPreset(presets[Number(card.dataset.preset)]))));
    const help = {
      formula: 'Calculated for every 15 minutes. The rule then decides what counts as low and high.',
      baseline_spread: 'The forecast minus the hourly model’s forecast, in DKK/MWh.',
      forecast: 'The forecast price, in DKK/MWh.',
      forecast_change: 'The forecast now minus the forecast that many steps earlier, in DKK/MWh.',
      csv: 'Only upload values you could have known at the time.',
    };
    el('labSignalHelp').textContent = help[el('labSignal').value];
  }
  function download(name, text) {
    const url = URL.createObjectURL(new Blob([text], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a'); link.href = url; link.download = name; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function parseCsv(text, fundamental = false) {
    // Quoted fields and CRLF are accepted; exactly two named columns are required.
    const rows = []; let row = [], cell = '', quoted = false;
    text = text.replace(/^\uFEFF/, '');
    for (let i=0; i<text.length; i++) {
      const char = text[i];
      if (char === '"') {
        if (quoted && text[i+1] === '"') { cell += '"'; i++; } else quoted = !quoted;
      } else if (!quoted && (char === ',' || char === '\n')) {
        row.push(cell.trim()); cell = '';
        if (char === '\n') { if (row.some(value => value !== '')) rows.push(row); row = []; }
      } else cell += char;
    }
    if (quoted) throw new Error('CSV contains an unclosed quote.');
    row.push(cell.trim()); if (row.some(value => value !== '')) rows.push(row);
    const header = rows.shift() || [], time = header.indexOf('HourUTC'), signal = header.indexOf('Signal');
    if (!fundamental && (header.length !== 2 || time < 0 || signal < 0)) throw new Error('CSV needs exactly two headers: HourUTC,Signal.');
    if (fundamental && (time < 0 || header.length < 2 || new Set(header).size !== header.length || header.some(key => !['HourUTC','demand','outages','wind','solar'].includes(key)))) throw new Error('Use HourUTC plus demand, outages, wind and/or solar columns.');
    if (!rows.length || rows.length > 20000) throw new Error('CSV must contain 1–20,000 data rows.');
    const seen = new Set();
    return rows.map((values, i) => {
      const stamp = values[time], value = values[signal];
      if (values.length !== header.length || !stamp || (!fundamental && (!value || !Number.isFinite(Number(value))))) throw new Error(`Invalid timestamp or numeric signal on CSV row ${i+2}.`);
      if (!/(Z|[+-]\d{2}:\d{2})$/i.test(stamp) || !Number.isFinite(Date.parse(stamp))) throw new Error(`CSV row ${i+2} needs an ISO timestamp with a timezone.`);
      const canonical = new Date(stamp).toISOString();
      if (seen.has(canonical)) throw new Error(`Duplicate timestamp on CSV row ${i+2}.`);
      seen.add(canonical);
      if (fundamental) {
        const row = {HourUTC:canonical};
        header.forEach((key,j) => {
          if (key === 'HourUTC') return;
          if (!values[j] || !Number.isFinite(Number(values[j]))) throw new Error(`CSV row ${i+2}: ${key} must be numeric; fill every included column.`);
          row[key] = Number(values[j]);
        });
        return row;
      }
      return {HourUTC:canonical, Signal:Number(value)};
    });
  }
  function request() {
    if (number('labLower') >= number('labUpper')) throw new Error('The low limit must be below the high limit.');
    if (el('labSignal').value === 'csv' && !records) throw new Error('Upload a valid signal CSV first.');
    const sizing = el('labSetup').value === 'prop' ? el('labSizing').value : 'fixed';
    if (sizing !== 'fixed' && !(number('labOuterLower') < number('labLower') && number('labUpper') < number('labOuterUpper')))
      throw new Error('The extreme limits must lie outside the low and high limits.');
    const efficiency = Math.sqrt(number('labEfficiency') / 100);
    return {
      reserves:el('labSetup').value === 'battery' && el('labReserves').checked,
      sizing, ...(sizing === 'fixed' ? {} : {outer_lower:number('labOuterLower'), outer_upper:number('labOuterUpper'), max_multiplier:number('labMaxSize')}),
      name:el('labName').value.trim() || 'Custom strategy', trading_setup:el('labSetup').value,
      forecast_col:el('labForecast').value, signal:el('labSignal').value,
      formula:el('labSignal').value === 'formula' ? el('labFormula').value : 'signal = -wind', fundamental_records:null,
      lower:number('labLower'), upper:number('labUpper'), direction:el('labDirection').value,
      lookback:el('labSignal').value === 'forecast_change' ? number('labLookback') : 4, evaluation:el('labEvaluation').value,
      battery:el('labSetup').value === 'battery' ? {capacity_mwh:number('labCapacity'), power_mw:number('labPower'), initial_soc_mwh:0,
        charge_efficiency:efficiency, discharge_efficiency:efficiency,
        charge_fee_per_mwh:number('labChargeFee'), discharge_fee_per_mwh:number('labSellFee')} : undefined,
      prop:el('labSetup').value === 'prop' ? {initial_capital_dkk:number('labCapital'), position_size_mwh:number('labPosition'),
        transaction_cost_dkk_per_mwh:number('labCost'), max_daily_loss_dkk:number('labLoss') || null} : undefined,
      signal_records:el('labSignal').value === 'csv' ? records : null,
    };
  }
  function draw() {
    if (!result) return;
    const canvas = el('labChart'), rect = canvas.getBoundingClientRect(), scale = window.devicePixelRatio || 1;
    if (!rect.width) { drawSignal(); return; }
    canvas.width = Math.round(rect.width * scale); canvas.height = Math.round(rect.height * scale);
    const ctx = canvas.getContext('2d'); ctx.scale(scale,scale); ctx.font = chartFont;
    const points = [0,...result.intervals.slice(0,replayCursor).map(row=>row.Cumulative_Cashflow)], now = points.at(-1);
    const low = Math.min(...points), high = Math.max(...points), pad = Math.max((high-low)*.1,1), min = low-pad, max = high+pad;
    const left = 65, right = rect.width-78, top = 4, bottom = rect.height-4, y = value => bottom-(value-min)/(max-min)*(bottom-top);
    const slots = Math.max(96,replayCursor), x = i => left+i/slots*(right-left), colour = now<0?'#ee7d86':'#5fbf88';
    ctx.strokeStyle = '#454a52'; ctx.beginPath(); ctx.moveTo(left,y(0)); ctx.lineTo(right,y(0)); ctx.stroke();
    ctx.fillStyle = '#9fa0a3'; ctx.textAlign = 'right'; ctx.fillText('0',left-9,y(0)+4);
    ctx.strokeStyle = colour; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
    points.forEach((value,i)=>i?ctx.lineTo(x(i),y(value)):ctx.moveTo(x(i),y(value))); ctx.stroke();
    if (replayCursor) { ctx.fillStyle = colour; ctx.textAlign = 'left'; ctx.font = `600 ${chartFont}`; ctx.fillText(format(Math.round(now)),x(replayCursor)+8,Math.min(bottom-2,Math.max(top+11,y(now)+4))); }
    drawSignal();
  }
  function drawSignal(pointer = null) {
    if (!result) return;
    const canvas=el('signalCanvas'), rect=canvas.getBoundingClientRect(), scale=window.devicePixelRatio||1;
    if (!rect.width) return;
    canvas.width=Math.round(rect.width*scale);canvas.height=Math.round(rect.height*scale);
    const ctx=canvas.getContext('2d');ctx.scale(scale,scale);ctx.font=chartFont;
    const span=el('chartWindow').value==='all'?result.intervals.length:Number(el('chartWindow').value);
    // While playing, the position is fractional: the window scrolls and the newest point is interpolated.
    const total=result.intervals.length, pos=replayTimer?Math.min(total,Math.max(replayCursor,replayFloat)):replayCursor;
    const cursor=Math.floor(pos), frac=cursor<total?pos-cursor:0;
    // The x-axis starts at one day and widens with the replay up to the chosen window (1 day, 1 week or the
    // whole test), then scrolls, so the lines use the chart's width from the start.
    const slots=Math.max(2,Math.min(span,total,Math.max(96,pos*1.06))), origin=Math.max(0,pos-slots);
    const start=Math.max(0,Math.floor(origin)), rows=result.intervals.slice(start,cursor);
    const ready=isReserve(result), left=65,right=rect.width-16,width=right-left,top=16,priceBottom=rect.height*(ready?.53:.55),signalTop=rect.height*(ready?.7:.67),bottom=rect.height-28;
    ctx.fillStyle='#9fa0a3';ctx.fillText('Signal, and the limits where the rule acts',left,signalTop-14);
    if (!rows.length) return;
    const extent=values=>{const lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.12,1);return [lo-pad,hi+pad];};
    // The price forecast the strategy traded on, from the selected forecast model (known day-ahead).
    const forecasts=(result.factors?.forecast||[]).slice(start,cursor);
    // The range the price should land in 8 times out of 10. Only the main forecast has one.
    const lows=(result.factors?.low||[]).slice(start,cursor), highs=(result.factors?.high||[]).slice(start,cursor);
    // The axes ease towards a new range while playing, so a new high or low does not make the lines jump.
    const axisKey=`${result.runId}|${span}`, ease=(name,target)=>{
      const shown=axis[name];
      if(!replayTimer||axis.key!==axisKey||!shown)return axis[name]=target;
      return axis[name]=[shown[0]+(target[0]-shown[0])*.2,shown[1]+(target[1]-shown[1])*.2];
    };
    const [priceMin,priceMax]=ease('price',extent([...rows.map(row=>row.Actual_Price),...forecasts.filter(Number.isFinite),...lows.filter(Number.isFinite),...highs.filter(Number.isFinite)]));
    const signals=rows.map(row=>row.Custom_Signal).filter(Number.isFinite);
    const [signalMin,signalMax]=ease('signal',extent([...signals,result.settings.lower,result.settings.upper]));
    axis.key=axisKey;
    const x=i=>left+(start+i-origin)/(slots-1)*width;
    // Values part-way to the next interval, drawn as the moving head of each line.
    const next=frac?result.intervals[cursor]:null, blend=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)?a+(b-a)*frac:null;
    const head={price:next?blend(rows.at(-1).Actual_Price,next.Actual_Price):null, forecast:next?blend(forecasts.at(-1),result.factors?.forecast?.[cursor]):null,
      signal:next?blend(rows.at(-1).Custom_Signal,next.Custom_Signal):null};
    const priceY=value=>priceBottom-(value-priceMin)/(priceMax-priceMin)*(priceBottom-top);
    const signalY=value=>bottom-(value-signalMin)/(signalMax-signalMin)*(bottom-signalTop);
    const band=width/(slots-1);
    ctx.save();ctx.beginPath();ctx.rect(left,0,width,rect.height);ctx.clip();
    rows.forEach((row,i)=>{
      // Shading deepens with position size, so sized-up intervals stand out.
      const alpha=Math.min(.5,.2*(row.Size_Multiplier||1));
      const dir=direction(row);
      ctx.fillStyle=dir>0?`rgba(95,191,136,${alpha})`:dir<0?`rgba(238,125,134,${alpha})`:'rgba(255,255,255,0)';
      ctx.fillRect(x(i)-band/2,top,band,priceBottom-top);ctx.fillRect(x(i)-band/2,signalTop,band,bottom-signalTop);
      if(ready){ctx.fillStyle=reserveColors[row.Reserve]||'#1d1f24';ctx.fillRect(x(i)-band/2,priceBottom+7,band+.5,9);}
    });
    // Copenhagen midnight separators, labelled when there is room.
    result.dayLabels ||= result.intervals.map(row=>dayLabel.format(new Date(row.HourUTC)));
    let lastLabelX=-Infinity;
    rows.forEach((row,i)=>{
      const label=result.dayLabels[start+i];
      if(i===0||label===result.dayLabels[start+i-1])return;
      ctx.strokeStyle='#2a2d33';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(i),top-4);ctx.lineTo(x(i),bottom);ctx.stroke();
      if(x(i)-lastLabelX>=56){ctx.fillStyle='#9fa0a3';ctx.textAlign='left';ctx.fillText(label,x(i)+4,top-4);lastLabelX=x(i);}
    });
    ctx.restore();
    ctx.strokeStyle='#2a2d33';ctx.lineWidth=1;
    // Gridlines at round prices (a 1/2/2.5/5 step), three to six of them.
    const rough=(priceMax-priceMin)/4,power=10**Math.floor(Math.log10(rough)),step=[1,2,2.5,5,10].map(m=>m*power).find(value=>value>=rough*.8);
    for(let value=Math.ceil(priceMin/step)*step;value<=priceMax;value+=step){
      const y=priceY(value);
      ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.textAlign='right';ctx.fillStyle='#9fa0a3';ctx.fillText(compact(value+0),left-9,y+4);
    }
    for(const threshold of [result.settings.lower,result.settings.upper]){
      ctx.setLineDash([4,5]);ctx.strokeStyle='#7d828a';ctx.beginPath();ctx.moveTo(left,signalY(threshold));ctx.lineTo(right,signalY(threshold));ctx.stroke();ctx.setLineDash([]);
      ctx.textAlign='right';ctx.fillText(format(threshold),left-9,signalY(threshold)+4);
    }
    function line(values,y,color,dash=[],lineWidth=2,headValue=null){ctx.strokeStyle=color;ctx.lineWidth=lineWidth;ctx.setLineDash(dash);ctx.beginPath();let connected=false;values.forEach((value,i)=>{if(!Number.isFinite(value)){connected=false;return;}if(connected)ctx.lineTo(x(i),y(value));else ctx.moveTo(x(i),y(value));connected=true;});if(connected&&Number.isFinite(headValue))ctx.lineTo(x(values.length-1+frac),y(headValue));ctx.stroke();ctx.setLineDash([]);}
    ctx.save();ctx.beginPath();ctx.rect(left,0,width+6,rect.height);ctx.clip();ctx.lineJoin='round';
    ctx.fillStyle='rgba(122,167,232,.17)';
    for(let i=0;i<lows.length;){
      if(!Number.isFinite(lows[i])){i++;continue;}
      let end=i;while(end+1<lows.length&&Number.isFinite(lows[end+1]))end++;
      ctx.beginPath();for(let k=i;k<=end;k++)ctx.lineTo(x(k),priceY(highs[k]));for(let k=end;k>=i;k--)ctx.lineTo(x(k),priceY(lows[k]));ctx.closePath();ctx.fill();
      i=end+1;
    }
    line(forecasts,priceY,'#7aa7e8',[5,4],1.6,head.forecast);line(rows.map(row=>row.Actual_Price),priceY,'#f3f3ef',[],1.8,head.price);line(rows.map(row=>row.Custom_Signal),signalY,'#dda04f',[],2,head.signal);
    ctx.restore();
    const inspected=pointer==null?rows.length-1:Math.min(rows.length-1,Math.round(Math.max(0,Math.min(1,pointer))*(slots-1)));
    // The marker follows the moving head while playing, or the pointer when hovering.
    const atHead=pointer==null, markerX=atHead?x(rows.length-1+frac):x(inspected);
    const row=rows[inspected];ctx.setLineDash([3,4]);ctx.strokeStyle='#7d828a';ctx.beginPath();ctx.moveTo(markerX,top);ctx.lineTo(markerX,bottom);ctx.stroke();ctx.setLineDash([]);
    const forecast=forecasts[inspected], markerForecast=atHead&&head.forecast!=null?head.forecast:forecast, markerPrice=atHead&&head.price!=null?head.price:row.Actual_Price;
    if(Number.isFinite(markerForecast)){ctx.fillStyle='#7aa7e8';ctx.beginPath();ctx.arc(markerX,priceY(markerForecast),3,0,Math.PI*2);ctx.fill();}
    ctx.fillStyle='#f3f3ef';ctx.beginPath();ctx.arc(markerX,priceY(markerPrice),3,0,Math.PI*2);ctx.fill();
    const stamp=row=>clock.format(new Date(row.HourUTC));
    ctx.fillStyle='#9fa0a3';ctx.textAlign='left';ctx.fillText(stamp(rows[0]),left,rect.height-11);
    ctx.textAlign='right';ctx.fillText(stamp(atHead?rows.at(-1):row),Math.min(right,Math.max(left+200,markerX)),rect.height-11);
    if(!atHead){  // hovering: the values at that moment
      const label=`Price ${compact(row.Actual_Price)}${Number.isFinite(forecast)?`, forecast ${compact(forecast)}${Number.isFinite(lows[inspected])?` (${compact(lows[inspected])} to ${compact(highs[inspected])})`:''}`:''}${ready?reserveNames[row.Reserve]?`, ${reserveNames[row.Reserve].toLowerCase()} reserve, ${compact(row.Reserve_Pay*4)} DKK an hour`:', not a reserve':''}`, wide=ctx.measureText(label).width;
      const at=Math.min(right-wide,Math.max(left,markerX+8));ctx.fillStyle='rgba(21,22,26,.92)';ctx.fillRect(at-4,top,wide+8,20);
      ctx.fillStyle='#f3f3ef';ctx.textAlign='left';ctx.fillText(label,at,top+15);
    }
  }
  function render() {
    const shown=result.intervals.slice(0,replayCursor);
    // Results cover the chart window (e.g. the last 7 days) ending at the replay time.
    const windowKey=el('chartWindow').value, span=spanOf(windowKey), windowName=chartWindows.find(([key])=>key===windowKey)[1];
    const windowed=Number.isFinite(span)?shown.slice(-span):shown;
    const prop=!isBattery(result), s=ReplayMath.stats(windowed,result.settings.prop.initial_capital_dkk);
    renderReplay();
    el('labResults').hidden=false; el('labResults').classList.remove('stale'); el('labExport').disabled=false;
    el('labResultTitle').textContent=shownName(result.name); el('rangeLegend').hidden=el('rangeNote').hidden=!result.factors?.low?.some(Number.isFinite); el('labCaveat').textContent=isBattery(result)?caveats.battery+(isReserve(result)?caveats.reserves:''):caveats.trader;
    document.querySelectorAll('[data-reserve-key]').forEach(key=>{key.hidden=!isReserve(result);}); el('reserveNote').hidden=!isReserve(result);
    el('reserveNoteRule').textContent=/\bbest_plan_reserves\b/.test(result.request?.formula||'')?', but this rule planned them with the reserves in mind':''; el('labOutcome').textContent=outcome(result); showSince();
    draw();
    // The detail sections only do their work while they are open.
    renderRobustness(); renderPortfolio();
    renderRisk();
    if(!el('numbersDetails').open)return;
    el('labPnl').textContent=format(s.total_cashflow); el('labPnl').className=s.total_cashflow>=0?'positive':'negative';
    el('labDrawdown').textContent=format(s.max_drawdown);
    renderNumbers(windowed);
    el('labWindow').textContent=windowed.length?`For ${windowName}, up to ${clock.format(new Date(windowed.at(-1).HourUTC))}. Change “Show” under the chart to see another period.`:'The replay is starting.';
    const body=el('labRows'); body.replaceChildren();
    const fragment=document.createDocumentFragment();
    let visibleCount=0;

    const did=action=>({long:'buy',short:'sell',charge:'buy',discharge:'sell',flat:'nothing',hold:'nothing',exit:'close',
      'imbalance-close-long':'close at day end','imbalance-close-short':'close at day end','risk-off':'stopped'}[action]||action);
    for (const row of windowed) {
      const tr=document.createElement('tr');
      const requested = prop ? ({charge:'buy',discharge:'sell',hold:'nothing'}[row.Signal_Action] || row.Signal_Action) : row.Signal_Action;
      for(const value of [row.HourUTC.replace('T',' ').replace('.000Z',''),format(row.Custom_Signal),requested,did(row.Action),format(row.Cashflow),format(row.Cumulative_Cashflow)]) {
        const td=document.createElement('td'); td.textContent=value;
        if (tr.children.length === 2 || tr.children.length === 3) {
          if (value === 'sell') td.className='negative';
          if (value === 'buy') td.className='positive';
        }
        tr.append(td);
      }
      const executed = prop ? ['long','short','exit','imbalance-close-long','imbalance-close-short'].includes(row.Action) : ['charge','discharge'].includes(row.Action) && Math.abs(row.Dispatch_MW)>0;
      if (executed) {fragment.append(tr); visibleCount++;}
    }
    body.append(fragment);
    el('labLogCount').textContent=`(${visibleCount.toLocaleString('en-GB')} intervals)`;
    el('labNoTrades').hidden=visibleCount!==0;
  }

  // ---- Risk & execution metrics over the chart window ----
  // P&L per complete day of a run: Prop days end at the daily close, battery days are full UTC dates.
  function dailyPnl(run) {
    const daily=[];let day=0;
    if(!isBattery(run)){for(const row of run.intervals){day+=row.Cashflow||0;if(row.Is_Day_End){daily.push(day);day=0;}}return daily;}
    const dates=new Map();
    for(const row of run.intervals){const date=row.HourUTC.slice(0,10),entry=dates.get(date)||[0,0];entry[0]+=row.Cashflow||0;entry[1]++;dates.set(date,entry);}
    return [...dates.values()].filter(([,count])=>count===96).map(([total])=>total);
  }
  function renderNumbers(rows) {
    let wins=0,active=0,gains=0,losses=0,turnover=0,gross=0,costs=0,previous=0;
    const hours=new Map();
    for(const row of rows){
      const cash=row.Cashflow||0,cost=row.Transaction_Cost||0,exposure=row.Position_MWh||0,dayEnd=Boolean(row.Is_Day_End);
      if(direction(row)){active++;if(cash-(row.Reserve_Pay||0)>0)wins++;}
      if(cash>0)gains+=cash;else losses-=cash;
      if(isBattery(result))turnover+=Math.abs(row.Dispatch_MW||0)*0.25;
      else{turnover+=Math.abs(exposure-previous)+(dayEnd?Math.abs(exposure):0);previous=dayEnd?0:exposure;}
      costs+=cost;gross+=cash+cost;
      const hour=row.HourUTC.slice(0,13);hours.set(hour,(hours.get(hour)||0)+cash);
    }
    el('rkReserveItem').hidden=!isReserve(result);
    if(isReserve(result)){el('rkReserve').textContent=format(Math.round(reservePay(rows)));el('rkReserveNote').textContent=`DKK, ready in ${format(rows.filter(row=>row.Reserve!=='none').length/4)} of ${format(rows.length/4)} hours`;}
    el('rkWin').textContent=active?`${format(wins/active*100)}%`:'—';
    el('rkPf').textContent=losses>0?format(gains/losses):'—';
    // Sharpe always covers the run's whole test period, not the chart window or the replay position: a
    // week of daily values is too few for a stable ratio.
    const daily=dailyPnl(result),sd=stdev(daily),mean=daily.reduce((a,b)=>a+b,0)/Math.max(1,daily.length);
    el('rkSharpe').textContent=daily.length>=3&&sd>0?format(mean/sd*Math.sqrt(365)):'—';
    el('rkSharpeNote').textContent=daily.length>=3?`yearly, from all ${daily.length} days`:'needs at least 3 full days';
    const hourly=[...hours.values()].sort((a,b)=>a-b),tail=Math.max(1,Math.ceil(hourly.length*.05));
    el('rkVar').textContent=hourly.length>=20?`${format(Math.max(0,-hourly[Math.floor(.05*(hourly.length-1))]))} / ${format(Math.max(0,-hourly.slice(0,tail).reduce((a,b)=>a+b,0)/tail))}`:'—';
    const rate=result.settings.prop?.transaction_cost_dkk_per_mwh??0,breakeven=turnover>0?gross/turnover:null;
    if(isBattery(result)){
      el('rkBreakeven').textContent='—';el('rkBreakeven').className='';
      el('rkBreakevenNote').textContent='for the trader only';
      el('rkTurnover').textContent=format(turnover);el('rkCostNote').textContent='MWh, charged and discharged';
      return;
    }
    el('rkBreakeven').textContent=breakeven==null?'—':format(breakeven);
    el('rkBreakeven').className=breakeven==null?'':breakeven>rate?'positive':'negative';
    el('rkBreakevenNote').textContent=breakeven==null?'no trades yet':`DKK/MWh, against ${format(rate)} assumed`;
    el('rkTurnover').textContent=format(turnover);
    el('rkCostNote').textContent=`MWh, costing ${format(costs)} DKK`;
  }

  // ---- Risk: the possible loss before each day, fetched when the section is opened ----
  let riskShown='';
  async function runRisk(run) {
    run.risk={status:'loading'};
    try{
      const response=await fetch('/api/custom-strategy/risk',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(run.request),signal:AbortSignal.timeout(60000)});
      const data=await response.json();
      if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:`The risk check failed (${response.status}).`);
      run.risk={status:'ready',data};
    }catch(error){run.risk={status:'error',message:error.message};}
    if(run===result)renderRisk();
  }
  function renderRisk() {
    if(!el('riskDetails').open||!result)return;
    if(!result.risk)runRisk(result);
    const risk=result.risk, ready=risk.status==='ready'&&risk.data.enough_days;
    // Replaying calls this on every step: only redraw for another result or chart width.
    const shown=`${result.runId}|${risk.status}|${el('risk').clientWidth}`;
    if(shown===riskShown)return;
    riskShown=shown;
    el('riskBody').hidden=!ready;el('riskStatus').hidden=ready;
    if(!ready){el('riskStatus').textContent=risk.status==='loading'?'Working out the limits…':risk.status==='error'?risk.message:'This rule trades on too few days to say how much it could lose.';return;}
    const {days,methods,checked_days:checked}=risk.data, last=days.at(-1), {limit,beyond}=last.forecast[0], [f]=methods.forecast, [p]=methods.past_prices;
    const dkk=value=>format(Math.round(Math.abs(value))), when=dateOnly.format(new Date(`${last.date}T12:00:00Z`));
    const chance=limit<0?`a 1 in 10 chance of losing more than ${dkk(limit)} DKK, and about ${dkk(beyond)} on average if that happened`:`a 1 in 10 chance of making less than ${dkk(limit)} DKK`;
    el('riskVerdict').textContent=`Take ${when}, the last day this rule traded. Before it started, ${shownName(result.name)} had ${chance}. It ended with a ${last.result<0?'loss':'profit'} of ${dkk(last.result)} DKK.`;
    const row=(name,m)=>{const tr=document.createElement('tr');[name,m.chance===.1?'1 in 10':'1 in 20',`${m.past_limit} of ${checked}`,format(Math.round(m.expected*10)/10),format(Math.round(m.average_limit)),m.p_value<.001?'< 0.001':m.p_value<.01?'< 0.01':m.p_value.toFixed(2)].forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if(i===5&&m.p_value<.05)td.className='p-none';tr.append(td);});return tr;};
    el('riskRows').replaceChildren(...methods.forecast.map(m=>row('The forecast',m)),...methods.past_prices.map(m=>row('Past prices',m)));
    const ratio=f.loss/p.loss, held=f.p_value>=.05?'about as often as they should':f.past_limit>f.expected?'too seldom, so losses were larger than promised':'more often than they should, so they were too careful';
    const money=value=>`${value<0?'a loss':'a profit'} of ${dkk(value)} DKK`;
    el('riskCompare').textContent=`The 1 in 10 limits from the forecast held ${held}. ${f.past_limit?`On the ${f.past_limit===1?'day':`${f.past_limit} days`} past the limit, the average was ${money(f.actual_beyond)}, against ${money(f.predicted_beyond)} predicted. `:''}${ratio<.95?'They fitted this rule better than limits from past prices.':ratio>1.05?`Limits from past prices fitted this rule better${p.p_value>=.05?'':p.past_limit<p.expected?', although they were too careful':', although they were passed too often'}, so here the forecast does not help to judge risk.`:'Limits from past prices did about equally well.'}`;
    drawRisk(days);
  }
  function drawRisk(days) {
    const canvas=el('riskCanvas'), rect=canvas.getBoundingClientRect(), scale=window.devicePixelRatio||1;
    if(!rect.width)return;
    canvas.width=Math.round(rect.width*scale);canvas.height=Math.round(rect.height*scale);
    const ctx=canvas.getContext('2d');ctx.scale(scale,scale);ctx.font=chartFont;
    const limits=days.map(day=>day.forecast[0].limit), values=[0,...days.map(day=>day.result),...limits], low=Math.min(...values), high=Math.max(...values), pad=(high-low)*.05||1;
    const left=70,right=rect.width-8,top=8,bottom=rect.height-24,y=value=>bottom-(value-low+pad)/(high-low+2*pad)*(bottom-top),slot=(right-left)/days.length;
    const rough=(high-low)/3,power=10**Math.floor(Math.log10(rough||1)),step=[1,2,2.5,5,10].map(m=>m*power).find(value=>value>=rough*.8);
    ctx.textAlign='right';
    for(let value=Math.ceil(low/step)*step;value<=high;value+=step){ctx.strokeStyle=Math.abs(value)<step/1e3?'#454a52':'#2a2d33';ctx.beginPath();ctx.moveTo(left,y(value));ctx.lineTo(right,y(value));ctx.stroke();ctx.fillStyle='#9fa0a3';ctx.fillText(compact(value+0),left-9,y(value)+4);}
    days.forEach((day,i)=>{ctx.fillStyle=day.result<limits[i]?'#ee7d86':'#5b626c';const from=y(0),to=y(day.result);ctx.fillRect(left+i*slot+slot*.15,Math.min(from,to),Math.max(1,slot*.7),Math.max(1,Math.abs(to-from)));});
    ctx.strokeStyle='#dda04f';ctx.lineWidth=2;ctx.beginPath();limits.forEach((value,i)=>{ctx.lineTo(left+i*slot,y(value));ctx.lineTo(left+(i+1)*slot,y(value));});ctx.stroke();
    ctx.fillStyle='#9fa0a3';const label=day=>dateOnly.format(new Date(`${day.date}T12:00:00Z`));
    ctx.textAlign='left';ctx.fillText(label(days[0]),left,rect.height-5);ctx.textAlign='right';ctx.fillText(label(days.at(-1)),right,rect.height-5);
  }

  // ---- Robustness: out-of-sample period and threshold sensitivity, fetched after each backtest ----
  let robustShown=null;
  async function runRobustness(run) {
    run.robustness={status:'loading'};if(run===result)renderRobustness();
    try{
      const response=await fetch('/api/custom-strategy/robustness',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(run.request),signal:AbortSignal.timeout(60000)});
      const data=await response.json();
      if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:`Robustness check failed (${response.status}).`);
      run.robustness={status:'ready',data};
    }catch(error){run.robustness={status:'error',message:error.message};}
    if(run===result)renderRobustness();
  }
  // What a run tests, from its own settings (not the form, which may have been edited since).
  function describeRun(run) {
    const s=run.settings, preset=presets.find(p=>p.name===run.name&&p.lower===s.lower&&p.upper===s.upper&&p.direction===s.direction);
    if(preset)return preset.desc.replace(/\.$/,'').replace(/^./,letter=>letter.toLowerCase());
    const signal={formula:s.formula.replace(/^signal\s*=\s*/,''), forecast_change:'the change in the forecast', forecast:'the forecast price',
      baseline_spread:'the forecast minus the hourly model', csv:'your signal'}[s.signal]||s.signal, low=s.direction==='buy_low';
    return `buy when ${signal} is ${low?'at or below':'at or above'} ${format(low?s.lower:s.upper)}, sell when it is ${low?'at or above':'at or below'} ${format(low?s.upper:s.lower)}`;
  }
  function renderRobustness() {
    if(!el('robustDetails').open)return;
    el('rbSubject').hidden=!result;
    if(result){el('rbSubjectName').textContent=shownName(result.name);el('rbSubjectRule').textContent=describeRun(result);}
    if(result&&!result.robustness&&result.request){runRobustness(result);return;}
    const state=result?.robustness;
    if(state===robustShown)return; robustShown=state;
    el('rbBody').hidden=state?.status!=='ready';
    el('rbSigBlock').hidden=state?.status!=='ready'||!state.data.significance;
    if(!state){el('rbStatus').textContent='Waiting for a result.';return;}
    if(state.status==='loading'){el('rbStatus').textContent='Checking…';return;}
    if(state.status==='error'){el('rbStatus').textContent=`The checks could not run: ${state.message}`;return;}
    const {periods,grid}=state.data;
    el('rbStatus').textContent='';
    const body=el('rbPeriods');body.replaceChildren();
    for(const key of ['earlier','test']){
      const period=periods[key],tr=document.createElement('tr'),label=document.createElement('td');
      label.textContent=period?.label||key;
      if(period&&!period.error){const small=document.createElement('small');small.textContent=`${dateOnly.format(new Date(period.start))} to ${dateOnly.format(new Date(period.end))}`;small.className='rb-dates';label.append(small);}
      tr.append(label);
      const values=period?.error?[period.error,'','','','']:[period.days,format(period.total_cashflow),format(period.pnl_per_day),period.win_rate==null?'—':`${format(period.win_rate*100)}%`,format(period.max_drawdown)];
      values.forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if((i===1||i===2)&&!period?.error)td.className=period.total_cashflow>0?'positive':period.total_cashflow<0?'negative':'';if(period?.error&&i===0)td.colSpan=5;if(!(period?.error&&i>0))tr.append(td);});
      body.append(tr);
    }
    const early=periods.earlier,late=periods.test,earlyName=early?.label?.toLowerCase(),lateName=late?.label?.toLowerCase();
    el('rbVerdict').textContent=early?.error||late?.error?'One period could not be evaluated with this rule.'
      :late.pnl_per_day<=0?`It lost money in the ${lateName} (${format(late.pnl_per_day)} DKK a day). In the ${earlyName} it made ${format(early.pnl_per_day)} a day.`
      :early.pnl_per_day<=0?`It lost money in the ${earlyName} (${format(early.pnl_per_day)} DKK a day), so the result in the ${lateName} may be specific to those days.`
      :`It made money in both periods: ${format(early.pnl_per_day)} DKK a day earlier, ${format(late.pnl_per_day)} in the ${lateName}.`;
    // Heatmap of P&L over nearby thresholds.
    const table=el('rbHeatmap');table.replaceChildren();
    const values=grid.pnl.flat().filter(v=>v!=null),maxAbs=Math.max(1,...values.map(Math.abs));
    const head=document.createElement('tr'),corner=document.createElement('th');corner.textContent='Low \\ high';head.append(corner);
    grid.uppers.forEach(upper=>{const th=document.createElement('th');th.textContent=compact(upper);head.append(th);});
    const thead=document.createElement('thead');thead.append(head);const tbody=document.createElement('tbody');
    grid.lowers.forEach((lower,i)=>{
      const tr=document.createElement('tr'),th=document.createElement('th');th.textContent=compact(lower);tr.append(th);
      grid.pnl[i].forEach((value,j)=>{const td=document.createElement('td');td.textContent=value==null?'—':compact(value);
        if(value!=null)td.style.background=value>=0?`rgba(95,191,136,${.06+.34*Math.abs(value)/maxAbs})`:`rgba(238,125,134,${.06+.34*Math.abs(value)/maxAbs})`;
        if(i===2&&j===2){td.className='rb-self';td.title='Your rule';}tr.append(td);});
      tbody.append(tr);
    });
    table.append(thead,tbody);
    const centre=grid.pnl[2][2],neighbours=[];
    for(let i=1;i<=3;i++)for(let j=1;j<=3;j++)if(!(i===2&&j===2)&&grid.pnl[i][j]!=null)neighbours.push(grid.pnl[i][j]);
    const profitable=values.filter(v=>v>0).length,average=neighbours.reduce((a,b)=>a+b,0)/Math.max(1,neighbours.length);
    el('rbPlateau').textContent=centre>0&&neighbours.length
      ?`Nearby settings keep ${Math.round(average/centre*100)}% of the profit on average, and ${profitable} of ${values.length} make money.`
      :`${profitable} of ${values.length} nearby settings make money.`;
    renderSignificance(state.data.significance);
  }
  // p-values for the run, plus a Bonferroni adjustment for how many rules were tried this session.
  function renderSignificance(sig) {
    const body=el('rbSig');body.replaceChildren();
    if(!sig)return;
    if(sig.error){el('rbSigVerdict').textContent=sig.error;return;}
    const tried=triedRules.size, pText=p=>p<0.001?'< 0.001':p.toFixed(3), pClass=p=>p<0.05?'p-strong':p<0.10?'p-weak':'p-none';
    const permutations=Boolean(sig.day_shuffle&&sig.timing_shift);
    const rows=[['Average day','The true daily profit is zero',`${format(sig.mean_daily)} DKK a day over ${sig.days} days (standard deviation ${format(sig.sd_daily)}, t = ${format(sig.t_stat)})`,sig.p_daily]];
    if(permutations)rows.push(
      ['Swap the days','The forecast for the day adds nothing to the usual daily pattern',`${format(sig.actual_gross)} DKK, or ${format(sig.day_shuffle.null_mean)} using another day’s trades`,sig.day_shuffle.p],
      ['Shift the hours','The time of day does not matter',`${format(sig.actual_gross)} DKK, or ${format(sig.timing_shift.null_mean)} with trades moved to other hours`,sig.timing_shift.p]);
    if(tried>1)rows.push(['Several tries',`You are looking at the best of ${tried} rules`,`first p-value times ${tried} (Bonferroni)`,Math.min(1,sig.p_daily*tried)]);
    for(const [test,hypothesis,evidence,p] of rows){
      const tr=document.createElement('tr');
      for(const value of [test,hypothesis,evidence,pText(p)]){const td=document.createElement('td');td.textContent=value;tr.append(td);}
      tr.lastChild.className=pClass(p);body.append(tr);
    }
    const p=sig.p_daily,shuffle=permutations?sig.day_shuffle.p:null;
    let verdict;
    const more=sig.days_needed_80pct_power?` About ${sig.days_needed_80pct_power} days of data would be needed to tell.`:'';
    if(!permutations)verdict=(p<0.05?'The profit is unlikely to be pure chance.':`With only ${sig.days} days, this could be chance.${more}`)
      +' The two shuffle tests do not apply to a battery, because it can only sell what it has charged.';
    else if(p<0.05&&shuffle<0.05)verdict='The profit is unlikely to be chance, and the forecast adds something beyond the usual daily pattern.';
    else if(p<0.05)verdict='The profit is unlikely to be chance, but another day’s trades would have earned most of it. The rule mainly follows the usual daily pattern, not the forecast for that day.';
    else verdict=`With only ${sig.days} days, this could be chance.${more}`;
    if(tried>1&&p<0.05&&p*tried>=0.05)verdict+=` Counting the ${tried} rules you tried, it is no longer convincing.`;
    el('rbSigVerdict').textContent=verdict;
  }

  // ---- Portfolio: net the selected runs into one book and re-simulate it with the Prop proxy rules ----
  const portfolio={include:new Map(),manual:new Map(),rowsKey:''};
  function hourlyPnl(run) {
    const hours=new Map();
    for(const row of run.intervals){const key=row.HourUTC.slice(0,13);hours.set(key,(hours.get(key)||0)+row.Cashflow);}
    return [...hours.values()];
  }
  function stdev(values) {
    if(values.length<2)return 0;
    const mean=values.reduce((a,b)=>a+b,0)/values.length;
    return Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1));
  }
  function correlation(a,b) {
    const sa=stdev(a),sb=stdev(b);if(!(sa>0&&sb>0))return null;
    const ma=a.reduce((x,y)=>x+y,0)/a.length,mb=b.reduce((x,y)=>x+y,0)/b.length;
    return a.reduce((sum,value,i)=>sum+(value-ma)*(b[i]-mb),0)/(a.length-1)/(sa*sb);
  }
  // Rolling performance weights, mirrored by rolling_weights in portfolio.py. Each day's weights come from the
  // runs' stand-alone P&L over the previous `window` days only: profit share (losses count as zero) scaled to
  // sum to the number of runs, blended with equal weights by `tilt`, capped at `cap` with the excess handed to
  // the uncapped runs. Days before a full window, and windows where no run made money, use equal weights.
  function rollingSettings() {
    return {window:Number(el('pfRollWindow').value)||10, tilt:Math.min(1,Math.max(0,(Number(el('pfRollTilt').value)||0)/100)),
      cap:Math.min(10,Math.max(1,Number(el('pfRollCap').value)||1))};
  }
  function rollingPath(members) {
    const rows=members[0].intervals, battery=isBattery(members[0]), n=members.length, dayOf=new Array(rows.length), {window,tilt,cap}=rollingSettings();
    let day=0, previous='';
    rows.forEach((row,t)=>{
      if(battery){const date=row.HourUTC.slice(0,10);if(t&&date!==previous)day++;previous=date;dayOf[t]=day;}
      else{dayOf[t]=day;if(row.Is_Day_End)day++;}
    });
    const count=dayOf.length?dayOf.at(-1)+1:0, daily=Array.from({length:count},()=>new Array(n).fill(0));
    members.forEach((run,i)=>run.intervals.forEach((row,t)=>{daily[dayOf[t]][i]+=row.Cashflow;}));
    const days=daily.map((_,k)=>{
      if(k<window)return new Array(n).fill(1);
      const positive=members.map((_,i)=>{let total=0;for(let j=k-window;j<k;j++)total+=daily[j][i];return Math.max(total,0);});
      const all=positive.reduce((a,b)=>a+b,0), weights=positive.map(value=>(1-tilt)+tilt*(all>0?value/all*n:1)), capped=new Array(n).fill(false);
      for(let pass=0;pass<n;pass++){
        const over=weights.map((value,i)=>value>cap+1e-12&&!capped[i]);
        if(!over.some(Boolean))break;
        over.forEach((isOver,i)=>{if(isOver)capped[i]=true;});
        const free=weights.reduce((total,value,i)=>total+(capped[i]?0:value),0), target=n-cap*capped.filter(Boolean).length;
        weights.forEach((value,i)=>{weights[i]=capped[i]?cap:free>0?value*Math.max(target,0)/free:value;});
      }
      return weights;
    });
    return {dayOf,days,window};
  }
  function portfolioWeights(members) {
    // Volatility is measured on the whole test (in-sample), from hourly P&L.
    const sigmas=members.map(run=>stdev(hourlyPnl(run))), mode=el('pfWeighting').value;
    if(mode==='rolling')return {sigmas,weights:members.map(()=>1),path:rollingPath(members)};
    if(mode==='manual')return {sigmas,weights:members.map(run=>Math.max(0,Number(portfolio.manual.get(run.runId)??1)||0))};
    if(mode==='equal')return {sigmas,weights:members.map(()=>1)};
    const inverse=sigmas.map(sigma=>sigma>0?1/sigma:0), mean=inverse.reduce((a,b)=>a+b,0)/Math.max(1,inverse.filter(v=>v>0).length);
    return {sigmas,weights:inverse.map(value=>mean>0?value/mean:0)};
  }
  // `path` (from rollingPath) makes the weights change by day; without it each run keeps its fixed weight.
  const weightAt=(weights,path)=>path?(t,i)=>path.days[path.dayOf[t]][i]:(t,i)=>weights[i];
  function simulateBook(members,weights,path) {
    const rows=members[0].intervals, n=rows.length, cap=Number(el('pfCap').value)||0, lossLimit=Number(el('pfLoss').value)||0, w=weightAt(weights,path);
    const {transaction_cost_dkk_per_mwh:costRate,imbalance_fee_dkk_per_mwh:imbalanceRate=1}=members[0].settings.prop;
    const book={cash:new Array(n),net:new Array(n),cost:new Array(n),standalone:new Array(n),standaloneCost:new Array(n),netTurnover:new Array(n),grossTurnover:new Array(n),capped:0,riskOff:0};
    let previous=0,dayPnl=0;const previousRun=members.map(()=>0);
    for(let t=0;t<n;t++){
      const row=rows[t], dayEnd=Boolean(row.Is_Day_End);
      let net=0,standalone=0,standaloneCost=0,grossTurnover=0;
      members.forEach((run,i)=>{
        const r=run.intervals[t], exposure=w(t,i)*(r.Position_MWh||0);
        net+=exposure; standalone+=w(t,i)*r.Cashflow; standaloneCost+=w(t,i)*(r.Transaction_Cost||0);
        grossTurnover+=Math.abs(exposure-previousRun[i])+(dayEnd?Math.abs(exposure):0); previousRun[i]=dayEnd?0:exposure;
      });
      if(cap>0&&Math.abs(net)>cap){net=Math.sign(net)*cap;book.capped++;}
      if(lossLimit>0&&dayPnl<=-lossLimit&&net!==0){net=0;book.riskOff++;}
      // Same settlement as the Prop proxy: next day-ahead move, or the imbalance spread when a position is open at day end.
      const move=dayEnd?(net!==0?row.Imbalance_Spread_DKK||0:0):(rows[t+1].Actual_Price-row.Actual_Price);
      const turnover=Math.abs(net-previous)+(dayEnd?Math.abs(net):0), cost=Math.abs(net-previous)*costRate+(dayEnd?Math.abs(net)*imbalanceRate:0);
      book.net[t]=net;book.cost[t]=cost;book.cash[t]=net*move-cost;book.netTurnover[t]=turnover;
      book.standalone[t]=standalone;book.standaloneCost[t]=standaloneCost;book.grossTurnover[t]=grossTurnover;
      dayPnl+=book.cash[t];previous=dayEnd?0:net;if(dayEnd)dayPnl=0;
    }
    return book;
  }
  // One shared battery: the runs' weighted MW requests are netted each interval (charge negative, discharge
  // positive) and the battery executes the net within its power and state-of-charge limits, like the run itself.
  function simulateBatteryBook(members,weights,path) {
    const rows=members[0].intervals, n=rows.length, cap=Number(el('pfCap').value)||0, lossLimit=Number(el('pfLoss').value)||0, w=weightAt(weights,path);
    const cfg=members[0].settings.battery, step=0.25, fees=s=>[(s.fee_per_mwh||0)+s.charge_fee_per_mwh,(s.fee_per_mwh||0)+s.discharge_fee_per_mwh];
    const [chargeFee,dischargeFee]=fees(cfg);
    const book={cash:new Array(n),net:new Array(n),cost:new Array(n),standalone:new Array(n),standaloneCost:new Array(n),netTurnover:new Array(n),grossTurnover:new Array(n),soc:new Array(n),capped:0,riskOff:0};
    let soc=Math.min(Math.max(cfg.initial_soc_mwh||0,0),cfg.capacity_mwh),day='',dayPnl=0;
    for(let t=0;t<n;t++){
      const row=rows[t];let request=0,standalone=0,standaloneCost=0,grossTurnover=0;
      members.forEach((run,i)=>{
        const r=run.intervals[t],mw=w(t,i)*(r.Dispatch_MW||0),[cf,df]=fees(run.settings.battery);
        request+=mw;standalone+=w(t,i)*r.Cashflow;standaloneCost+=Math.abs(mw)*step*(mw<0?cf:df);grossTurnover+=Math.abs(mw)*step;
      });
      let power=Math.min(Math.abs(request),cfg.power_mw);
      if(cap>0&&Math.abs(request)>cap){power=Math.min(power,cap);book.capped++;}
      // The daily loss limit uses UTC dates, as in the battery simulator; the battery keeps its charge while idle.
      const date=row.HourUTC.slice(0,10);if(date!==day){day=date;dayPnl=0;}
      let dispatch=0,cost=0,cash=0;
      if(lossLimit>0&&dayPnl<=-lossLimit)book.riskOff++;
      else if(request<0&&soc<cfg.capacity_mwh){
        dispatch=-Math.min(power,(cfg.capacity_mwh-soc)/(step*cfg.charge_efficiency));const energy=-dispatch*step;
        soc+=energy*cfg.charge_efficiency;cost=energy*chargeFee;cash=-energy*row.Actual_Price-cost;
      }else if(request>0&&soc>0){
        dispatch=Math.min(power,soc*cfg.discharge_efficiency/step);const energy=dispatch*step;
        soc-=energy/cfg.discharge_efficiency;cost=energy*dischargeFee;cash=energy*row.Actual_Price-cost;
      }
      soc=Math.min(Math.max(soc,0),cfg.capacity_mwh);dayPnl+=cash;
      // Charging buys power, so it is drawn like a long position.
      book.net[t]=-dispatch;book.cost[t]=cost;book.cash[t]=cash;book.soc[t]=soc;book.netTurnover[t]=Math.abs(dispatch)*step;
      book.standalone[t]=standalone;book.standaloneCost[t]=standaloneCost;book.grossTurnover[t]=grossTurnover;
    }
    if(isReserve(members[0]))standReady(book,cfg,members[0]);
    return book;
  }
  // Pay for what the shared battery leaves free, mirrored by stand_ready in reserves.py: 10 MW in whole blocks of four hours.
  function standReady(book,cfg,run) {
    const f=run.factors, n=book.cash.length, mw=run.summary.reserve_mw, before=t=>t?book.soc[t-1]:Math.min(Math.max(cfg.initial_soc_mwh||0,0),cfg.capacity_mwh);
    const held=mw*1.25, room=mw*.5, limits={
      fcr:[cfg.power_mw-held,cfg.power_mw-held,room/cfg.discharge_efficiency,cfg.capacity_mwh-room*cfg.charge_efficiency],
      mfrr:[cfg.power_mw,cfg.power_mw-mw,mw*2/cfg.discharge_efficiency,cfg.capacity_mwh]};
    book.reserve=0;
    for(let from=0,to;from<n;from=to){
      to=from+1;while(to<n&&f.block[to]===f.block[from])to++;
      if(f.block[from]<0)continue;
      let low=before(from),high=low,bought=0,sold=0,best=null,promised=0;
      for(let t=from;t<to;t++){low=Math.min(low,book.soc[t]);high=Math.max(high,book.soc[t]);bought=Math.max(bought,book.net[t]);sold=Math.max(sold,-book.net[t]);}
      for(const kind of ['fcr','mfrr']){
        const [buy,sell,least,most]=limits[kind],known=f[`${kind}_before`][from];
        if(bought<=buy+1e-6&&sold<=sell+1e-6&&low>=least-1e-6&&high<=most+1e-6&&known>promised){best=kind;promised=known;}
      }
      if(best)for(let t=from;t<to;t++){const pay=(f[`${best}_pay`][t]||0)*mw/4;book.cash[t]+=pay;book.reserve+=pay;}
    }
  }
  function sum(values,from,to){let total=0;for(let i=from;i<to;i++)total+=values[i];return total;}
  function renderPortfolio() {
    if(!el('bookDetails').open)return;
    const battery=isBattery(runs[0]), first=runs[0]?.intervals[0];
    const ready=runs.length>=2&&(battery?first?.Dispatch_MW!==undefined&&Boolean(runs[0].settings.battery)
      :first?.Position_MWh!==undefined&&first?.Is_Day_End!==undefined);
    el('pfEmpty').textContent='Loading rules to combine…';
    el('pfIntro').textContent=battery
      ?'One battery follows several rules at once. When two rules want opposite things they cancel out, and the battery does the rest as far as its size allows.'
      :'Several rules trade as one. When two rules want opposite things they cancel out, which saves trading costs. Swap any of them or change its weight.';
    el('pfCapLabel').textContent=battery?'Power limit, MW':'Position limit, MWh';
    el('pfExposureLabel').textContent=battery?'Average / largest power':'Average / largest position';
    el('pfSavedLabel').textContent=battery?'Fees avoided':'Costs saved';
    el('pfEmpty').hidden=ready; el('pfBody').hidden=!ready;
    maybeFillBook();
    if(!ready){bookKey='';return;}
    // Rebuild weight inputs only when the runs or weighting mode change, so typing is not interrupted by the replay.
    const mode=el('pfWeighting').value, key=runs.map(run=>run.runId).join(',')+'|'+mode;
    if(key!==portfolio.rowsKey){
      portfolio.rowsKey=key; const body=el('pfWeightRows'); body.replaceChildren();
      runs.forEach((run,i)=>{
        const tr=document.createElement('tr');tr.dataset.run=run.runId;
        const name=document.createElement('td'),picker=document.createElement('select');
        picker.setAttribute('aria-label',`Strategy in book slot ${i+1}`);picker.style.color=runColors[i];
        const current=presets.findIndex(p=>p.name===run.name);
        if(current<0){const custom=document.createElement('option');custom.value='';custom.textContent=run.name;picker.append(custom);}
        presets.forEach((p,j)=>{const option=document.createElement('option');option.value=String(j);option.textContent=shownName(p.name);option.disabled=Boolean(p.sizing)&&isBattery(run)||Boolean(p.reserves)&&!isReserve(run);picker.append(option);});
        picker.value=current<0?'':String(current);
        picker.addEventListener('change',()=>replaceSlot(i,presets[Number(picker.value)],picker));
        name.append(picker);
        const includeCell=document.createElement('td'),include=document.createElement('input');include.type='checkbox';include.checked=portfolio.include.get(run.runId)!==false;include.setAttribute('aria-label',`Include run ${run.runId} in the book`);
        include.addEventListener('change',()=>{portfolio.include.set(run.runId,include.checked);renderPortfolio();});includeCell.append(include);
        const weightCell=document.createElement('td'),weight=document.createElement('input');weight.type='number';weight.min='0';weight.max='10';weight.step='0.1';weight.readOnly=mode!=='manual';weight.setAttribute('aria-label',`Weight for run ${run.runId}`);
        weight.value=String(portfolio.manual.get(run.runId)??1);
        weight.addEventListener('input',()=>{portfolio.manual.set(run.runId,Number(weight.value));renderPortfolio();});weightCell.append(weight);
        const sigma=document.createElement('td'),pnl=document.createElement('td');
        tr.append(name,includeCell,weightCell,sigma,pnl);body.append(tr);
      });
    }
    const members=runs.filter(run=>portfolio.include.get(run.runId)!==false), rolling=mode==='rolling';
    document.querySelectorAll('.pf-rolling').forEach(control=>{control.hidden=!rolling;});
    el('pfWeightChart').hidden=!rolling; el('pfLegendEqual').hidden=!rolling;
    el('pfWeightHead').textContent=rolling?'Weight now':'Weight';
    const {sigmas,weights,path}=members.length?portfolioWeights(members):{sigmas:[],weights:[]};
    const windowKey=el('chartWindow').value, span=spanOf(windowKey), windowName=chartWindows.find(([k])=>k===windowKey)[1];
    const to=replayCursor, from=Number.isFinite(span)?Math.max(0,to-span):0;
    for(const tr of el('pfWeightRows').children){
      const run=runs.find(item=>item.runId===tr.dataset.run), index=members.indexOf(run), cells=tr.children;
      const shown=index<0?0:path?path.days[path.dayOf[Math.max(0,Math.min(run.intervals.length,to)-1)]][index]:weights[index];
      if(mode!=='manual')cells[2].firstChild.value=shown.toFixed(2);
      cells[3].textContent=compact(stdev(hourlyPnl(run)));
      const pnl=sum(run.intervals.map(row=>row.Cashflow),from,to);cells[4].textContent=format(pnl);cells[4].className=pnl>0?'positive':pnl<0?'negative':'';
    }
    if(!members.length||!weights.some(w=>w>0)){
      for(const id of ['pfPnl','pfStandalone','pfSaved','pfDrawdown','pfExposure','pfDiversification'])el(id).textContent='—';
      el('pfNotes').textContent='Include at least one run with a weight above 0.';el('pfCorr').replaceChildren();drawPortfolio(null,0,0);drawWeights(null);return;
    }
    scheduleBookRobustness(members,weights,rolling);
    const simulate=battery?simulateBatteryBook:simulateBook, book=simulate(members,weights,path);
    // With rolling weights the equal-weight book is kept alongside as the comparison.
    if(rolling)book.equal=simulate(members,weights).cash;
    const pnl=sum(book.cash,from,to), standalone=sum(book.standalone,from,to), saved=sum(book.standaloneCost,from,to)-sum(book.cost,from,to);
    let cumulative=0,peak=0,drawdown=0,exposureSum=0,exposureMax=0;
    for(let t=from;t<to;t++){cumulative+=book.cash[t];peak=Math.max(peak,cumulative);drawdown=Math.max(drawdown,peak-cumulative);const absolute=Math.abs(book.net[t]);exposureSum+=absolute;exposureMax=Math.max(exposureMax,absolute);}
    el('pfPnl').textContent=format(pnl);el('pfPnl').className=pnl>0?'positive':pnl<0?'negative':'';
    el('pfPnlNote').textContent=`DKK, ${windowName}${rolling?`; ${format(sum(book.equal,from,to))} with equal weights`:''}`;
    el('pfStandalone').textContent=format(standalone);el('pfStandalone').className=standalone>0?'positive':standalone<0?'negative':'';
    el('pfSaved').textContent=format(saved);
    el('pfTurnover').textContent=`DKK; ${format(sum(book.netTurnover,from,to))} MWh instead of ${format(sum(book.grossTurnover,from,to))}`;
    el('pfDrawdown').textContent=format(drawdown);
    el('pfExposure').textContent=to>from?`${compact(exposureSum/(to-from))} / ${compact(exposureMax)} ${battery?'MW':'MWh'}`:'—';
    el('pfLimits').textContent=book.capped||book.riskOff?`limits used ${book.capped+book.riskOff} times`:'limits not reached';
    // Diversification and correlation use hourly P&L over the whole test.
    const hourly=members.map(hourlyPnl), w=weightAt(weights,path), length=members[0].intervals.length;
    const average=members.map((_,i)=>{let total=0;for(let t=0;t<length;t++)total+=w(t,i);return total/length;});
    const hours=new Map();
    members.forEach((run,i)=>run.intervals.forEach((row,t)=>{const hour=row.HourUTC.slice(0,13);hours.set(hour,(hours.get(hour)||0)+w(t,i)*row.Cashflow);}));
    const combined=[...hours.values()], bookSigma=stdev(combined), weightedSigma=sigmas.reduce((total,sigma,i)=>total+average[i]*sigma,0);
    el('pfDiversification').textContent=members.length>1&&bookSigma>0?`${format(weightedSigma/bookSigma)}×`:'—';
    const table=el('pfCorr');table.replaceChildren();
    const head=document.createElement('tr');head.append(document.createElement('th'));
    members.forEach(run=>{const th=document.createElement('th');th.textContent=String(runs.indexOf(run)+1);head.append(th);});
    const thead=document.createElement('thead');thead.append(head);const tbody=document.createElement('tbody');
    members.forEach((run,i)=>{
      const tr=document.createElement('tr'),name=document.createElement('td');name.textContent=`${runs.indexOf(run)+1}. ${shownName(run.name)}`;tr.append(name);
      members.forEach((_,j)=>{const td=document.createElement('td'),value=i===j?1:correlation(hourly[i],hourly[j]);td.textContent=value==null?'—':format(value);
        if(value!=null&&i!==j)td.style.background=value>=0?`rgba(122,167,232,${Math.min(.4,Math.abs(value)*.4)})`:`rgba(95,191,136,${Math.min(.5,Math.abs(value)*.5)})`;tr.append(td);});
      tbody.append(tr);
    });
    table.append(thead,tbody);
    const rule=rollingSettings(), notes=['Volatility, correlation and diversification are measured on the same days as the result, so read them as a description, not a forecast.'];
    if(battery)notes.push('There is one battery here but one per rule in “run separately”, so the combination moves less energy.');
    if(book.reserve!=null)notes.push(`Over the whole test the one battery is paid ${format(Math.round(book.reserve))} DKK for standing in as a reserve with what the rules together leave free.`);
    if(rolling)notes.push(`Each day’s weights use only the ${path.window} days before it: a rule’s share of the profit moves its weight up to ${Math.round(rule.tilt*100)}% of the way from equal, and never above ${format(rule.cap)}. This helps while the same rules keep winning and hurts when they take turns.`);
    el('pfNotes').textContent=notes.join(' ');
    drawPortfolio(book,from,to);
    drawWeights(rolling?path:null,members,from,to);
  }
  // Daily weights as step lines, one per run in its run colour, labelled at the right edge.
  function drawWeights(path,members,from,to) {
    const canvas=el('pfWeightCanvas'),rect=canvas.getBoundingClientRect(),scale=window.devicePixelRatio||1;
    if(!rect.width)return;
    canvas.width=Math.round(rect.width*scale);canvas.height=Math.round(rect.height*scale);
    const ctx=canvas.getContext('2d');ctx.scale(scale,scale);ctx.font=chartFont;
    if(!path||!to)return;
    const n=path.dayOf.length,left=4,right=rect.width-70,top=10,bottom=rect.height-8,x=i=>left+i/(n-1)*(right-left);
    const max=Math.max(1.2,...path.days.flat())*1.08,y=value=>bottom-value/max*(bottom-top);
    ctx.fillStyle='rgba(122,167,232,.06)';ctx.fillRect(x(from),top,Math.max(1,x(Math.max(from,to-1))-x(from)),bottom-top);
    ctx.setLineDash([3,4]);ctx.strokeStyle='#7d828a';ctx.beginPath();ctx.moveTo(left,y(1));ctx.lineTo(right,y(1));ctx.stroke();ctx.setLineDash([]);
    const ends=[];
    members.forEach((run,i)=>{
      ctx.strokeStyle=runColors[runs.indexOf(run)];ctx.lineWidth=2;ctx.beginPath();let last=0;
      for(let t=0;t<to;t++){const value=y(path.days[path.dayOf[t]][i]);if(t){ctx.lineTo(x(t),last);ctx.lineTo(x(t),value);}else ctx.moveTo(x(t),value);last=value;}
      ctx.stroke();ends.push({run,value:path.days[path.dayOf[to-1]][i],y:last});
    });
    // Direct labels at the replay time, nudged apart so they stay readable.
    ends.sort((a,b)=>a.y-b.y);
    ends.forEach((end,k)=>{if(k&&end.y-ends[k-1].y<11)end.y=ends[k-1].y+11;});
    const shift=Math.max(0,(ends.at(-1)?.y||0)-bottom);
    ctx.textAlign='left';
    ends.forEach(end=>{ctx.fillStyle=runColors[runs.indexOf(end.run)];ctx.fillRect(right+6,end.y-shift-5,6,6);ctx.fillStyle='#f3f3ef';ctx.fillText(`${runs.indexOf(end.run)+1}: ${format(end.value)}`,right+16,end.y-shift+2);});
  }
  // ---- Book slots: five starter strategies when the book comes into view, each replaceable from its row ----
  const starterBook=['Cheapest 20% / priciest 20%','Forecast momentum','Night long, evening short','Daily z-score reversion','Power vs gas'];
  let bookVisible=false,filling=false;
  new IntersectionObserver(entries=>{bookVisible=entries.some(entry=>entry.isIntersecting);if(bookVisible)maybeFillBook();},{rootMargin:'300px 0px'}).observe(el('portfolio'));
  function presetPayload(p) {
    const payload={...request(),name:p.name,signal:p.signal||'formula',formula:p.formula||'signal = -wind',lookback:p.lookback||4,
      direction:p.direction,lower:p.lower,upper:p.upper,forecast_col:p.forecast||'Prediction',sizing:p.sizing||'fixed',fundamental_records:null,signal_records:null};
    delete payload.outer_lower;delete payload.outer_upper;delete payload.max_multiplier;
    if(p.reserves)payload.reserves=true;
    if(p.sizing)Object.assign(payload,{outer_lower:p.outerLower,outer_upper:p.outerUpper,max_multiplier:p.maxSize});
    return payload;
  }
  async function runPreset(p) {
    const payload=presetPayload(p);
    const response=await fetch('/api/custom-strategy',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(60000)});
    const data=await response.json();
    if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:`Backtest failed (${response.status}).`);
    data.request=payload;return data;
  }
  async function maybeFillBook() {
    if(filling||!bookVisible||!result||busy||runs.length>=5)return;
    const missing=starterBook.filter(name=>!runs.some(run=>run.name===name)).slice(0,5-runs.length);
    if(!missing.length)return;
    filling=true;const fillStatus=el('pfFillStatus');fillStatus.hidden=false;const setup=result.trading_setup;
    try{
      for(const [i,name] of missing.entries()){
        fillStatus.textContent=`Loading rules to combine, ${i+1} of ${missing.length}…`;
        const data=await runPreset(presets.find(p=>p.name===name));
        if(result?.trading_setup!==setup)break;  // the setup was switched while loading
        insertRun(data,{makeCurrent:false});
        if(result)render();
      }
      fillStatus.hidden=true;
    }catch(error){fillStatus.textContent=`Could not load the rules: ${error.message}`;}
    finally{filling=false;}
  }
  async function replaceSlot(slot,p,picker) {
    if(!p)return;
    picker.disabled=true;const fillStatus=el('pfFillStatus');fillStatus.hidden=false;fillStatus.textContent=`Testing ${p.name}…`;
    try{
      const data=await runPreset(p);
      if(!insertRun(data,{makeCurrent:false,slot})){fillStatus.textContent=`${p.name} is already included.`;portfolio.rowsKey='';render();return;}
      fillStatus.hidden=true;portfolio.rowsKey='';render();
    }catch(error){fillStatus.textContent=`Could not test ${p.name}: ${error.message}`;portfolio.rowsKey='';render();}
  }

  // ---- Book robustness: recomputed on the server whenever the book's runs, weights, cap or loss limit change ----
  let bookTimer=null,bookSerial=0,bookKey='',bookState=null;
  const pValueText=p=>p<0.001?'< 0.001':p.toFixed(3), pValueClass=p=>p<0.05?'p-strong':p<0.10?'p-weak':'p-none';
  function scheduleBookRobustness(members,weights,rolling=false) {
    const cap=Number(el('pfCap').value)||0,loss=Number(el('pfLoss').value)||0,roll=rolling?rollingSettings():null;
    const included=members.map((run,i)=>[run,weights[i]]).filter(([,weight])=>weight>0);
    const key=JSON.stringify([included.map(([run,weight])=>[run.runId,Number(weight.toFixed(4))]),cap,loss,roll]);
    if(key===bookKey)return;
    bookKey=key;clearTimeout(bookTimer);const serial=++bookSerial;
    const names=included.map(([run,weight])=>`#${run.runId} ${run.name}${roll?'':` ×${weight.toFixed(2)}`}`);
    if(roll)names.push(`rolling weights (${roll.window} days, ${Math.round(roll.tilt*100)}% tilt, max ${roll.cap}×)`);
    const weighting=roll?{weighting:'rolling',rolling_window_days:roll.window,rolling_tilt:roll.tilt,rolling_cap:roll.cap}:{};
    if(included.length<2){bookState={status:'idle'};renderBookRobustness();return;}
    bookState={status:'loading',names};renderBookRobustness();
    bookTimer=setTimeout(async()=>{
      try{
        const response=await fetch('/api/portfolio/robustness',{method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(90000),
          body:JSON.stringify({runs:included.map(([run])=>run.request),weights:included.map(([,weight])=>weight),cap_mwh:cap,daily_loss_limit_dkk:loss,...weighting})});
        const data=await response.json();
        if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:`Book robustness failed (${response.status}).`);
        if(serial===bookSerial){bookState={status:'ready',data,names};renderBookRobustness();}
      }catch(error){if(serial===bookSerial){bookState={status:'error',message:error.message,names};renderBookRobustness();}}
    },700);
  }
  function renderBookRobustness() {
    const state=bookState,periodsBody=el('pfRobustPeriods'),sigBody=el('pfRobustSig');
    periodsBody.replaceChildren();sigBody.replaceChildren();el('pfRobustVerdict').textContent='';
    const status=el('pfRobustStatus');
    if(!state||state.status==='idle'){status.textContent='Include at least two rules.';return;}
    if(state.status==='loading'){status.textContent='Checking…';return;}
    if(state.status==='error'){status.textContent=`The check could not run: ${state.message}`;return;}
    const {periods,significance:sig}=state.data;
    status.textContent='';
    const row=(cells,classes=[])=>{const tr=document.createElement('tr');cells.forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if(classes[i])td.className=classes[i];tr.append(td);});return tr;};
    for(const key of ['earlier','test']){
      const p=periods[key],sign=p.total_cashflow>0?'positive':p.total_cashflow<0?'negative':'';
      periodsBody.append(row([p.label,p.days,format(p.total_cashflow),format(p.pnl_per_day),p.win_rate==null?'—':`${format(p.win_rate*100)}%`,format(p.max_drawdown)],['',  '',sign,sign,'','']));
    }
    if(sig&&!sig.error){
      for(const [name,evidence,p] of [
        ['Average day',`${format(sig.mean_daily)} DKK a day over ${sig.days} days (standard deviation ${format(sig.sd_daily)})`,sig.p_daily],
        ...(sig.day_shuffle&&sig.timing_shift?[
          ['Swap the days',`${format(sig.actual_gross)} DKK, or ${format(sig.day_shuffle.null_mean)} using another day’s trades`,sig.day_shuffle.p],
          ['Shift the hours',`${format(sig.actual_gross)} DKK, or ${format(sig.timing_shift.null_mean)} with trades moved to other hours`,sig.timing_shift.p]]:[]),
      ])sigBody.append(row([name,evidence,pValueText(p)],['','',pValueClass(p)]));
    }
    const early=periods.earlier,late=periods.test;
    const both=early.pnl_per_day>0&&late.pnl_per_day>0;
    el('pfRobustVerdict').textContent=(both?`The combination made money in both periods (${format(early.pnl_per_day)} and ${format(late.pnl_per_day)} DKK a day).`
      :`The combination did not make money in both periods (${format(early.pnl_per_day)} and ${format(late.pnl_per_day)} DKK a day).`)
      +(sig&&!sig.error?(sig.p_daily<0.05?' That is unlikely to be chance':' It could still be chance')
      +(!sig.day_shuffle?'.':sig.day_shuffle.p<0.05?', and the forecasts add something beyond the usual daily pattern.':', but it mainly follows the usual daily pattern.'):'')
      +(late.equal_weight_cashflow==null?'':` With equal weights it made ${format(early.equal_weight_cashflow)} and ${format(late.equal_weight_cashflow)} DKK, against ${format(early.total_cashflow)} and ${format(late.total_cashflow)} here.`);
  }

  function drawPortfolio(book,from,to) {
    const canvas=el('portfolioCanvas'),rect=canvas.getBoundingClientRect(),scale=window.devicePixelRatio||1;
    if(!rect.width)return;
    canvas.width=Math.round(rect.width*scale);canvas.height=Math.round(rect.height*scale);
    const ctx=canvas.getContext('2d');ctx.scale(scale,scale);ctx.font=chartFont;
    if(!book||!to)return;
    const n=book.cash.length,left=4,right=rect.width-70,top=8,lineBottom=rect.height*.66,barTop=rect.height*.74,bottom=rect.height-4,width=right-left;
    const x=i=>left+i/(n-1)*width;
    const bookCum=[],sumCum=[];let a=0,b=0;
    for(let t=0;t<to;t++){a+=book.cash[t];b+=book.standalone[t];bookCum.push(a);sumCum.push(b);}
    const equalCum=[];if(book.equal){let c=0;for(let t=0;t<to;t++){c+=book.equal[t];equalCum.push(c);}}
    const values=[0,...bookCum,...sumCum,...equalCum],lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.1,1),min=lo-pad,max=hi+pad;
    const y=value=>lineBottom-(value-min)/(max-min)*(lineBottom-top);
    // Shade the chart window the results refer to.
    ctx.fillStyle='rgba(122,167,232,.06)';ctx.fillRect(x(from),top,Math.max(1,x(Math.max(from,to-1))-x(from)),bottom-top);
    ctx.setLineDash([3,4]);ctx.strokeStyle='#7d828a';ctx.beginPath();ctx.moveTo(left,y(0));ctx.lineTo(right,y(0));ctx.stroke();ctx.setLineDash([]);
    const path=(series,color,dash)=>{ctx.lineJoin='round';ctx.strokeStyle=color;ctx.lineWidth=dash.length?1.5:2.2;ctx.setLineDash(dash);ctx.beginPath();series.forEach((value,i)=>i?ctx.lineTo(x(i),y(value)):ctx.moveTo(x(i),y(value)));ctx.stroke();ctx.setLineDash([]);};
    path(sumCum,'#7d828a',[5,4]);if(equalCum.length)path(equalCum,'#e58b57',[2,3]);path(bookCum,'#7aa7e8',[]);
    const maxNet=Math.max(1,...book.net.map(Math.abs)),mid=(barTop+bottom)/2,barWidth=Math.max(1,width/n);
    for(let t=0;t<to;t++){const h=book.net[t]/maxNet*(bottom-barTop)/2;if(!h)continue;ctx.fillStyle=h>0?'rgba(95,191,136,.6)':'rgba(238,125,134,.6)';ctx.fillRect(x(t),h>0?mid-h:mid,barWidth,Math.abs(h));}
    ctx.fillStyle='#9fa0a3';ctx.textAlign='left';
    ctx.fillText(compact(hi),right+8,top+8);ctx.fillText(compact(lo),right+8,lineBottom);ctx.fillText(`±${compact(maxNet)} ${book.soc?'MW':'MWh'}`,right+8,mid+4);
  }
  ['pfWeighting','pfCap','pfLoss','pfRollWindow','pfRollTilt','pfRollCap'].forEach(id=>el(id).addEventListener('input',()=>{if(result)renderPortfolio();}));
  // Enter in a portfolio input must not submit the backtest form.
  el('portfolio').addEventListener('keydown',event=>{if(event.key==='Enter'&&event.target.matches('input'))event.preventDefault();});
  el('labForm').addEventListener('submit',async event=>{
    event.preventDefault(); if(busy || readingFile)return;
    let payload; try{payload=request();}catch(error){status(error.message,true);return;}
    pauseReplay(); busy=true; el('labForm').setAttribute('aria-busy','true');
    el('labForm').querySelectorAll('input,select,textarea,button').forEach(input=>{input.disabled=true;});
    status('Testing…'); el('labRun').textContent='Testing…';
    try {
      const response=await fetch('/api/custom-strategy',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(60000)});
      const data=await response.json();
      if(!response.ok)throw new Error(Array.isArray(data.detail)?data.detail.map(item=>item.msg).join(' '):(data.detail || `Backtest failed (${response.status}).`));
      data.request=payload; addRun(data); render(); playWhenVisible(); status('Done. The result is in the chart above.');
      el('replayLaunchStatus').hidden=true;
    }catch(error){status(error.message,true);if(!result){el('replayLaunchStatus').hidden=false;el('replayLaunchStatus').textContent='The prices could not load. '+error.message;}}
    finally{busy=false;el('labForm').removeAttribute('aria-busy');el('labRun').textContent='Test this rule';el('labForm').querySelectorAll('input,select,textarea,button').forEach(input=>{input.disabled=false;});updateFields();}
  });
  fields.forEach(id=>el(id).addEventListener('input',()=>{updateFields();dirty();}));
  el('labCsv').addEventListener('change',async()=>{
    records=null; dirty(); const file=el('labCsv').files[0];
    if(!file){el('labCsvStatus').textContent='No file loaded.';return;}
    readingFile=true;el('labRun').disabled=true;
    try{if(file.size>2000000)throw new Error('CSV must be smaller than 2 MB.');records=parseCsv(await file.text());el('labCsvStatus').textContent=`${records.length.toLocaleString('en-GB')} signal rows loaded.`;status('CSV loaded. Run the backtest to validate timestamp coverage.');}
    catch(error){el('labCsvStatus').textContent=error.message;status(error.message,true);}
    finally{readingFile=false;el('labRun').disabled=false;}
  });
  el('labTemplate').addEventListener('click',async()=>{
    try{const response=await fetch('/api/results');if(!response.ok)throw new Error('Could not load the saved timestamps.');const data=await response.json();download('signal-template.csv','HourUTC,Signal\n'+data.prices.map(row=>`${row.HourUTC},0`).join('\n'));status('Template downloaded. Replace the zero signals with your values.');}
    catch(error){status(error.message,true);}
  });
  el('labExport').addEventListener('click',()=>{
    if(!result)return; const keys=Object.keys(result.intervals[0]);
    const quote=value=>'"'+String(value??'').replaceAll('"','""')+'"';
    download('custom-strategy-results.csv',keys.join(',')+'\n'+result.intervals.map(row=>keys.map(key=>quote(row[key])).join(',')).join('\n'));
  });
  document.querySelectorAll('[data-variable]').forEach(button => button.addEventListener('click', () => {
    const editor=el('labFormula');
    editor.setRangeText(button.dataset.variable,editor.selectionStart,editor.selectionEnd,'end');
    editor.focus(); dirty();
  }));
  function startReplay(from=0) {
    pauseReplay();replayCursor=from;render();
    // Advance continuously: the chart is redrawn every frame, the heavier result panels a few times a second.
    replayFloat=replayCursor; let last=performance.now();
    const frame=now=>{
      if(!result){pauseReplay();return;}
      const total=result.intervals.length;
      replayFloat=Math.min(total,replayFloat+Number(el('replaySpeed').value)*Math.min(.1,(now-last)/1000)); last=now;
      const cursor=Math.floor(replayFloat), done=replayFloat>=total;
      if(done){pauseReplay();replayCursor=total;render();return;}
      if(cursor!==replayCursor&&now-lastHeavyRender>=125){replayCursor=cursor;lastHeavyRender=now;render();}
      else drawSignal();
      replayTimer=requestAnimationFrame(frame);
    };
    replayTimer=requestAnimationFrame(frame);replayButtons();
  }
  // The position bar only appears while the pointer or keyboard focus is on the graph or its controls. After a
  // touch it stays for a few seconds.
  let scrubTimer=null, scrubHover=false;
  const scrubShow=()=>{clearTimeout(scrubTimer);el('replayCursor').classList.add('is-shown');};
  const scrubHide=delay=>{clearTimeout(scrubTimer);scrubTimer=setTimeout(()=>{
    if(!scrubHover&&document.activeElement!==el('replayCursor'))el('replayCursor').classList.remove('is-shown');},delay);};
  document.querySelectorAll('#replayWorkspace .sl-chart, #replayWorkspace .legend, #replayWorkspace .replay-controls').forEach(zone=>{
    zone.addEventListener('pointerenter',event=>{scrubHover=event.pointerType==='mouse';scrubShow();});
    zone.addEventListener('pointerleave',event=>{scrubHover=false;scrubHide(event.pointerType==='mouse'?600:4000);});
    zone.addEventListener('pointerdown',()=>{scrubShow();if(!scrubHover)scrubHide(4000);});
    zone.addEventListener('focusin',scrubShow);
    zone.addEventListener('focusout',()=>scrubHide(600));
  });
  el('replayCursor').addEventListener('input',()=>{scrubShow();if(!scrubHover)scrubHide(4000);});
  el('replayEnd').addEventListener('click',()=>{if(!result)return;pauseReplay();replayCursor=result.intervals.length;render();});
  el('replayCursor').addEventListener('input',()=>{if(!result)return;pauseReplay();replayCursor=Number(el('replayCursor').value);render();});
  window.addEventListener('pagehide',pauseReplay);
  // A detail section fills itself in when it is opened.
  ['robustDetails','riskDetails','numbersDetails','bookDetails'].forEach(id=>el(id).addEventListener('toggle',()=>{if(el(id).open&&result)render();}));
  // The chosen period is shown at once: a replay that has not come that far yet skips ahead to where it is full.
  el('chartWindow').addEventListener('change',()=>{
    if(!result)return;
    const total=result.intervals.length, needed=Math.min(total,spanOf(el('chartWindow').value));
    if(replayCursor<needed){
      if(needed===total)pauseReplay();
      replayCursor=needed;replayFloat=Math.max(replayFloat,needed);
    }
    render();
  });
  // Choosing a speed also sets a chart that stands still going: from where it is, or from the start if it is at the
  // end. That is the only way to see the replay for visitors who prefer reduced motion.
  el('replaySpeed').addEventListener('change',()=>{
    if(result&&!replayTimer)startReplay(replayCursor<result.intervals.length?replayCursor:0);
  });
  document.querySelectorAll('[data-setup]').forEach(button=>button.addEventListener('click',()=>{
    if(busy||readingFile||el('labSetup').value===button.dataset.setup)return;
    el('labSetup').value=button.dataset.setup;withoutReserves();updateFields();dirty();el('labForm').requestSubmit();
  }));
  // The plan made around the reserves means nothing without them, so its place is taken by the plain best plan.
  function withoutReserves() {
    if(!reserveRule()||(el('labSetup').value==='battery'&&el('labReserves').checked))return;
    const plain=presets.find(p=>p.name==='Best plan for the forecast');
    el('labFormula').value=plain.formula;el('labName').value=plain.name;el('labLower').value=plain.lower;el('labUpper').value=plain.upper;el('labDirection').value=plain.direction;
  }
  el('labReserves').addEventListener('change',()=>{
    if(busy||readingFile)return;
    withoutReserves();updateFields();dirty();el('labForm').requestSubmit();
  });
  el('pfWeighting').addEventListener('change',()=>{if(result)renderPortfolio();});
  el('signalCanvas').addEventListener('mousemove',event=>{
    const bounds=el('signalCanvas').getBoundingClientRect();drawSignal((event.clientX-bounds.left-65)/(bounds.width-81));
  });
  el('signalCanvas').addEventListener('mouseleave',()=>drawSignal());
  // The inline editor behaves like a one-line code cell: Enter runs it, Shift+Enter adds a line.
  el('labFormula').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();el('labForm').requestSubmit();}});
  window.addEventListener('resize',()=>{draw();if(result)renderPortfolio();}); updateFields();
  fetch('/strategy-presets.json').then(response=>{if(!response.ok)throw new Error(`HTTP ${response.status}`);return response.json();})
    .then(list=>{presets.push(...list);buildLibrary();applyPreset(presets.find(p=>p.name==='Cheapest 20% / priciest 20%'));})  // the lab opens on this rule
    .catch(error=>{status(`The ready-made rules could not load (${error.message}).`,true);el('labForm').requestSubmit();});
})();
