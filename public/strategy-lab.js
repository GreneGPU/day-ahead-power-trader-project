(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const number = id => Number(el(id).value);
  // Decimals only where they carry information: none from 1,000 up.
  const format = value => value == null ? '—' : Number(value).toLocaleString('en-GB', {maximumFractionDigits: Math.abs(value) >= 1000 ? 0 : 2});
  const fields = ['labFormula','labName','labSignal','labForecast','labLookback','labDirection','labLower','labUpper','labSizing','labOuterLower','labOuterUpper','labMaxSize','labEvaluation','labSetup','labCapacity','labPower','labEfficiency','labChargeFee','labSellFee','labCapital','labPosition','labCost','labLoss'];
  let fundamentals = null;
  let initialReplay = true;
  let replayCursor = 0, replayTimer = null, runSerial = 0;
  // While playing, the replay position is fractional (replayFloat) so the chart glides; replayCursor is its whole part.
  let replayFloat = 0, lastHeavyRender = 0;
  const axis = {key:'', price:null, signal:null};
  const triedRules = new Set();
  const runs = [], runColors = ['#4fe0b0','#a5b4fc','#f5b54a','#ff8fab','#7dd3fc'];
  const chartFont = '11px ui-monospace,SFMono-Regular,Consolas,monospace';
  const dayLabel = new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Copenhagen',weekday:'short',day:'numeric'});
  // Saved model inputs shown as tiles above the replay chart: [key in result.factors, label, unit].
  const factorTiles = [['wind','Wind','MW'],['solar','Solar','MW'],['demand','Demand','MW'],['forecast','Price forecast','DKK'],
    ['baseline','Hourly baseline','DKK'],['temperature','Temperature · 1d lag',''],['gas','Gas price · 1d lag',''],['rank','Forecast daily rank','/100']];
  // Strategy library. Thresholds sit near the 20th/80th percentiles of each signal in the saved DK1 data.
  // buy_low: long when signal <= lower, short when signal >= upper; buy_high is the mirror image.
  // Loaded from /strategy-presets.json at start-up; the benchmark comparison runs the same file as fixed rules.
  const presets = [];
  function presetRule(p) {
    const low=p.direction==='buy_low';
    const sizing=p.sizing==='step'?` · ${p.maxSize}× beyond ${p.outerLower}/${p.outerUpper}`:p.sizing==='scaled'?` · up to ${p.maxSize}× at ${p.outerLower}/${p.outerUpper}`:'';
    return `${(p.formula||'signal = forecast change, 1h').replace(/^signal = /,'')} · long ${low?'≤':'≥'} ${low?p.lower:p.upper} · short ${low?'≥':'≤'} ${low?p.upper:p.lower}${sizing}`;
  }
  function sizeSummary() {
    const size=format(number('labPosition')), sizing=el('labSizing').value, max=format(number('labMaxSize'));
    if(sizing==='fixed')return `size = ${size} MWh · fixed`;
    const outer=`${el('labOuterLower').value} / ${el('labOuterUpper').value}`;
    return sizing==='step'?`size = ${size} MWh · ${max}× beyond ${outer}`:`size = ${size} MWh · scales to ${max}× at ${outer}`;
  }
  function buildLibrary() {
    el('strategyLibrary').replaceChildren(...presets.map((p,i)=>{
      const card=document.createElement('button');card.type='button';card.className='strategy-card';card.dataset.preset=String(i);card.setAttribute('aria-pressed','false');
      const add=(parent,tag,cls,text='')=>{const node=document.createElement(tag);if(cls)node.className=cls;node.textContent=text;parent.append(node);return node;};
      add(card,'span','tag',p.tag);add(card,'b','',p.name);add(card,'small','',p.desc);
      // The rule as the signal plus one chip per side, so a threshold never wraps away from its label.
      const [signal,...conditions]=presetRule(p).split(' · '),rule=add(card,'span','rule');add(rule,'code','',signal).style.flexBasis='100%';
      conditions.forEach(text=>add(rule,'span',`chip ${text.split(' ')[0]}`,text));
      card.addEventListener('click',()=>applyPreset(p));
      return card;
    }));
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
    if(p.sizing){el('labOuterLower').value=p.outerLower;el('labOuterUpper').value=p.outerUpper;el('labMaxSize').value=p.maxSize;}
    updateFields(); dirty(); initialReplay=true; el('labForm').requestSubmit();
  }
  function compact(value) {return value==null||!Number.isFinite(value)?'—':Number(value).toLocaleString('en-GB',{maximumFractionDigits:Math.abs(value)>=100?0:2});}
  function buildFactors() {
    el('factorGrid').replaceChildren(...factorTiles.map(([key,label,unit])=>{
      const tile=document.createElement('div');tile.className='factor';tile.dataset.factor=key;
      const name=document.createElement('span');name.textContent=label;
      const value=document.createElement('strong');value.textContent='—';
      if(unit){const small=document.createElement('small');small.textContent=unit;value.append(small);}
      const delta=document.createElement('i');delta.className='flat';delta.textContent='';
      tile.append(name,value,delta);return tile;
    }));
  }
  function renderFactors() {
    const i=replayCursor-1;
    for(const tile of el('factorGrid').children){
      const series=result?.factors?.[tile.dataset.factor], value=i>=0?series?.[i]:null, previous=i>0?series?.[i-1]:null;
      tile.querySelector('strong').firstChild.textContent=compact(value)+(tile.querySelector('small')?' ':'');
      const delta=tile.querySelector('i'), change=value!=null&&previous!=null?value-previous:null;
      delta.className=change>0?'up':change<0?'down':'flat';
      delta.textContent=change==null?'':change===0?'±0':`${change>0?'▲':'▼'} ${compact(Math.abs(change))}`;
      delta.title=change==null?'':'Change since the previous 15-minute interval';
    }
  }
  // Start the replay once the panel is on screen (it sits below the fold on the landing page).
  function playWhenVisible() {
    const start=()=>{if(result&&!replayTimer&&replayCursor===0)el('replayPlay').click();};
    if(!('IntersectionObserver' in window)){start();return;}
    const observer=new IntersectionObserver(entries=>{if(entries.some(entry=>entry.isIntersecting)){observer.disconnect();start();}},{rootMargin:'0px 0px -40% 0px'});
    observer.observe(el('replayWorkspace'));
  }
  function pauseReplay() {
    if(replayTimer&&result)replayCursor=Math.min(result.intervals.length,Math.max(replayCursor,Math.floor(replayFloat)));
    cancelAnimationFrame(replayTimer);replayTimer=null;el('replayPlay').textContent='Play';
  }
  function addRun(data) {pauseReplay();insertRun(data);}
  // Add a run to the comparison and book. Runs on other timestamps or another setup start a new comparison;
  // the same rule run again replaces its earlier copy, so it is never counted twice. With ``slot`` the run
  // replaces that book slot; with makeCurrent false the replay keeps showing the current run.
  function insertRun(data,{makeCurrent=true,slot=null}={}) {
    const signature=(data.trading_setup||'')+'|'+data.intervals.map(row=>row.HourUTC).join('|');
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
    if(makeCurrent){result=data;replayCursor=0;}
    else if(!result||!runs.includes(result))result=data;
    el('replayRun').replaceChildren();
    for(const run of runs){const option=document.createElement('option');option.value=run.runId;option.textContent=`#${run.runId} ${run.name}: ${run.settings.signal==='formula'?run.settings.formula:run.settings.signal}`;el('replayRun').append(option);}
    el('replayRun').value=result.runId;
    return true;
  }
  // A rule's identity is everything in its request except the display name.
  function ruleKey(request) {const {name,...rule}=request||{};return JSON.stringify(rule);}
  function positionName(value) {return value>0?'Long':value<0?'Short':'Flat';}
  const isBattery=run=>run?.trading_setup==='battery';
  // +1 buys (long / charge), -1 sells (short / discharge), 0 flat or idle.
  function direction(row) {return row?.Position!==undefined?Math.sign(row.Position):row?.Action==='charge'?1:row?.Action==='discharge'?-1:0;}
  function positionText(row,run) {
    if(isBattery(run))return row?.Action==='charge'?'Charging':row?.Action==='discharge'?'Discharging':'Idle';
    return positionName(row?.Position||0)+(row?.Size_Multiplier>1?` ${format(row.Size_Multiplier)}×`:'');
  }
  function renderReplay() {
    el('replayCursor').max=result.intervals.length;el('replayCursor').value=replayCursor;
    const row=result.intervals[replayCursor-1];
    el('replayTime').textContent=row?`${row.HourUTC.slice(0,16).replace('T',' ')} UTC · interval ${replayCursor.toLocaleString('en-GB')} / ${result.intervals.length.toLocaleString('en-GB')}`:'Start of test · no intervals completed';
    el('replayPrice').textContent=row?compact(row.Actual_Price):'—';
    renderFactors();
    const strength=row?ReplayMath.strength(row.Custom_Signal,result.settings):null;
    el('replaySignal').textContent=row?format(row.Custom_Signal):'-';
    el('replayStrength').textContent=strength==null?'-':`${format(strength)}%`;
    el('replayStrength').className=strength>=100?'positive':strength<=-100?'negative':'';
    const battery=isBattery(result),dir=direction(row);
    el('replayPositionLabel').textContent=battery?'Battery':'Position';
    el('replayPosition').textContent=battery?positionText(row,result):positionName(row?.Position||0);
    el('replayPosition').className=dir>0?'positive':dir<0?'negative':'';
    el('replayExposure').textContent=battery?`${format(Math.abs(row?.Dispatch_MW||0))} MW`
      :row?`${format(row.Position_MWh)} MWh${row.Size_Multiplier>1?` · ${format(row.Size_Multiplier)}×`:''}`:'0 MWh';
    el('replayAfterLabel').textContent=battery?'State of charge':'After settlement';
    el('replayAfter').textContent=battery?`${format(row?.State_Of_Charge_MWh||0)} MWh`:positionName(row?.Position_After_Settlement||0);
    const netCashflow=row?.Cumulative_Cashflow||0;
    el('replayNetCashflow').textContent=format(netCashflow);
    el('replayNetCashflow').className=netCashflow>0?'positive':netCashflow<0?'negative':'';
    const body=el('replayComparisons');body.replaceChildren();
    const current=el('chartWindow').value;
    el('replayRunsTable').querySelectorAll('th[data-window]').forEach(th=>th.classList.toggle('is-window',th.dataset.window===current));
    runs.forEach((run,i)=>{
      const interval=run.intervals[replayCursor-1], strength=interval?ReplayMath.strength(interval.Custom_Signal,run.settings):null;
      const tr=document.createElement('tr');
      for(const value of [`#${run.runId} ${run.name}`,interval?format(interval.Custom_Signal):'-',strength==null?'-':`${format(strength)}%`,positionText(interval,run)]){
        const td=document.createElement('td');td.textContent=value;tr.append(td);
      }
      for(const [key] of chartWindows){
        const td=document.createElement('td'),pnl=periodPnl(run,spanOf(key));
        td.textContent=format(pnl);td.className=(pnl>0?'positive':pnl<0?'negative':'')+(key===current?' is-window':'');tr.append(td);
      }
      tr.firstChild.style.color=runColors[i];body.append(tr);
    });
  }
  // Chart windows double as reporting periods: rolling 24 hours, 7 days, or the whole test, ending at the replay time.
  const chartWindows=[['96','last 24 hours'],['672','last 7 days'],['all','whole test']];
  function spanOf(key) {return key==='all'?Infinity:Number(key);}
  function periodPnl(run,span) {
    const end=run.intervals[replayCursor-1]?.Cumulative_Cashflow||0, before=replayCursor-1-span;
    return end-(Number.isFinite(span)&&before>=0?run.intervals[before].Cumulative_Cashflow:0);
  }
  let records = null, result = null, busy = false, readingFile = false;
  function status(text, error = false) { el('labStatus').textContent = text; el('labStatus').className = error ? 'error' : ''; }
  function dirty() {
    pauseReplay();
    if (!result) return;
    el('labResults').classList.add('stale'); el('labExport').disabled = true;
    status('Rules changed. Run again to update the results.');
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
    el('labSizing').disabled = busy || !prop;
    document.querySelectorAll('[data-setup]').forEach(button => {button.setAttribute('aria-pressed', String(button.dataset.setup === el('labSetup').value)); button.disabled = busy;});
    el('strategyLibrary').querySelectorAll('[data-preset]').forEach(card => {
      const sizingOnly = Boolean(presets[Number(card.dataset.preset)].sizing);
      card.disabled = busy || (!prop && sizingOnly);
      card.title = !prop && sizingOnly ? 'Dynamic sizing is available for the Prop proxy only' : '';
    });
    const formula = el('labSignal').value === 'formula';
    el('labFormulaFields').hidden = !formula; el('labFormulaExtras').hidden = !formula;
    el('labSourceNote').hidden = formula;
    el('labSourceNote').textContent = formula ? '' : `Signal source: ${el('labSignal').selectedOptions[0].textContent}. Switch to “Write a formula” in Strategy settings to code your own.`;
    el('labCsvFields').hidden = !csv; el('labForecastFields').hidden = csv;
    el('labLookbackFields').hidden = !change;
    el('labBatteryFields').hidden = prop; el('labPropFields').hidden = !prop;
    el('labSizingFields').hidden = el('labSizing').value === 'fixed';
    el('labSizeSummary').textContent = prop ? sizeSummary()
      : `battery = ${format(number('labCapacity'))} MWh / ${format(number('labPower'))} MW · ${format(number('labEfficiency'))}% round trip · fees ${format(number('labChargeFee'))} / ${format(number('labSellFee'))} DKK/MWh`;
    for (const id of ['labBatteryFields','labPropFields','labForecastFields','labLookbackFields','labCsvFields','labFormulaFields','labFormulaExtras','labSizingFields']) {
      el(id).querySelectorAll('input,select,textarea,button').forEach(input => { input.disabled = busy || el(id).hidden; });
    }
    const buy = prop ? 'long' : 'charge', sell = prop ? 'short' : 'discharge';
    const low = el('labDirection').value === 'buy_low';
    el('labRuleSummary').textContent = `position = ${low ? buy : sell} if signal ≤ ${el('labLower').value} · ${low ? sell : buy} if signal ≥ ${el('labUpper').value} · else ${prop ? 'flat' : 'hold'}`;
    el('strategyLibrary').querySelectorAll('[data-preset]').forEach(card => card.setAttribute('aria-pressed', String(matchesPreset(presets[Number(card.dataset.preset)]))));
    const help = {
      formula: 'Your formula is calculated at each timestamp. Set the direction and thresholds to turn the signal into positions.',
      baseline_spread: 'Forecast minus the hourly baseline, in DKK/MWh. Negative values mean the forecast is lower.',
      forecast: 'The forecast price in DKK/MWh. Set thresholds in the same units.',
      forecast_change: 'Current forecast minus the forecast that many intervals earlier, in DKK/MWh. Missing warm-up history produces a hold.',
      csv: 'Thresholds use your signal’s units. Only upload values you could have known at decision time; the tool cannot verify their provenance.',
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
    if (number('labLower') >= number('labUpper')) throw new Error('Lower threshold must be below upper threshold.');
    if (el('labSignal').value === 'csv' && !records) throw new Error('Upload a valid signal CSV first.');
    const sizing = el('labSetup').value === 'prop' ? el('labSizing').value : 'fixed';
    if (sizing !== 'fixed' && !(number('labOuterLower') < number('labLower') && number('labUpper') < number('labOuterUpper')))
      throw new Error('Outer thresholds must lie beyond the entry thresholds: outer lower < lower and outer upper > upper.');
    const efficiency = Math.sqrt(number('labEfficiency') / 100);
    return {
      sizing, ...(sizing === 'fixed' ? {} : {outer_lower:number('labOuterLower'), outer_upper:number('labOuterUpper'), max_multiplier:number('labMaxSize')}),
      name:el('labName').value.trim() || 'Custom strategy', trading_setup:el('labSetup').value,
      forecast_col:el('labForecast').value, signal:el('labSignal').value,
      formula:el('labSignal').value === 'formula' ? el('labFormula').value : 'signal = -wind', fundamental_records:el('labSignal').value === 'formula' ? fundamentals : null,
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
    canvas.width = Math.round(rect.width * scale); canvas.height = Math.round(rect.height * scale);
    const ctx = canvas.getContext('2d'); ctx.scale(scale,scale);
    const series=runs.map(run=>[0,...run.intervals.slice(0,replayCursor).map(row=>row.Cumulative_Cashflow)]);
    const values=series.flat();
    // Compact sparkline: min/max labels on the right, dashed zero line when P&L crosses zero.
    const low = Math.min(...values), high = Math.max(...values), pad = Math.max((high-low)*.1,1);
    const min = low-pad, max = high+pad, left = 0, right = rect.width-64, top = 6, bottom = rect.height-6;
    const y = value => bottom-(value-min)/(max-min)*(bottom-top);
    ctx.font = chartFont; ctx.lineWidth = 1; ctx.textAlign = 'left';
    if (min < 0 && max > 0) { ctx.setLineDash([3,4]); ctx.strokeStyle='#33416f'; ctx.beginPath(); ctx.moveTo(left,y(0)); ctx.lineTo(right,y(0)); ctx.stroke(); ctx.setLineDash([]); }
    const active = runs.indexOf(result);
    series.forEach((points,j)=>{
      ctx.lineJoin='round';ctx.strokeStyle=runColors[j];ctx.lineWidth=j===active?2.2:1.4;ctx.globalAlpha=j===active?1:.6;ctx.beginPath();
      points.forEach((value,i)=>{const x=left+i/result.intervals.length*(right-left);if(i===0)ctx.moveTo(x,y(value));else ctx.lineTo(x,y(value));});ctx.stroke();
    });
    ctx.globalAlpha=1; ctx.fillStyle='#9aa8cc';
    ctx.fillText(compact(high),right+8,top+8); ctx.fillText(compact(low),right+8,bottom-2);
    drawSignal();
  }
  function drawSignal(pointer = null, light = false) {
    if (!result || el('replayWorkspace').hidden) return;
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
    const left=65,right=rect.width-16,width=right-left,top=16,priceBottom=rect.height*.55,signalTop=rect.height*.67,bottom=rect.height-28;
    ctx.fillStyle='#9aa8cc';ctx.fillText('SIGNAL · formula output units',left,signalTop-14);
    if (!rows.length) {
      ctx.fillText('Press Play to reveal',left,65);
      ctx.fillText('completed intervals.',left,83);
      el('signalChartStatus').textContent='No intervals completed yet. Use the replay controls below.';
      return;
    }
    const extent=values=>{const lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.12,1);return [lo-pad,hi+pad];};
    // The price forecast the strategy traded on, from the selected forecast model (known day-ahead).
    const forecasts=(result.factors?.forecast||[]).slice(start,cursor);
    // The axes ease towards a new range while playing, so a new high or low does not make the lines jump.
    const axisKey=`${result.runId}|${span}`, ease=(name,target)=>{
      const shown=axis[name];
      if(!replayTimer||axis.key!==axisKey||!shown)return axis[name]=target;
      return axis[name]=[shown[0]+(target[0]-shown[0])*.2,shown[1]+(target[1]-shown[1])*.2];
    };
    const [priceMin,priceMax]=ease('price',extent([...rows.map(row=>row.Actual_Price),...forecasts.filter(Number.isFinite)]));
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
      ctx.fillStyle=dir>0?`rgba(79,224,176,${alpha})`:dir<0?`rgba(255,143,171,${alpha})`:'rgba(255,255,255,0)';
      ctx.fillRect(x(i)-band/2,top,band,priceBottom-top);ctx.fillRect(x(i)-band/2,signalTop,band,bottom-signalTop);
    });
    // Copenhagen midnight separators, labelled when there is room.
    result.dayLabels ||= result.intervals.map(row=>dayLabel.format(new Date(row.HourUTC)));
    let lastLabelX=-Infinity;
    rows.forEach((row,i)=>{
      const label=result.dayLabels[start+i];
      if(i===0||label===result.dayLabels[start+i-1])return;
      ctx.strokeStyle='#2a3868';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(i),top-4);ctx.lineTo(x(i),bottom);ctx.stroke();
      if(x(i)-lastLabelX>=56){ctx.fillStyle='#7d8bb3';ctx.textAlign='left';ctx.fillText(label,x(i)+4,top-4);lastLabelX=x(i);}
    });
    ctx.restore();
    ctx.strokeStyle='#243159';ctx.lineWidth=1;
    // Gridlines at round prices (a 1/2/2.5/5 step), three to six of them.
    const rough=(priceMax-priceMin)/4,power=10**Math.floor(Math.log10(rough)),step=[1,2,2.5,5,10].map(m=>m*power).find(value=>value>=rough*.8);
    for(let value=Math.ceil(priceMin/step)*step;value<=priceMax;value+=step){
      const y=priceY(value);
      ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.textAlign='right';ctx.fillStyle='#9aa8cc';ctx.fillText(compact(value+0),left-9,y+4);
    }
    for(const threshold of [result.settings.lower,result.settings.upper]){
      ctx.setLineDash([4,5]);ctx.strokeStyle='#8193bf';ctx.beginPath();ctx.moveTo(left,signalY(threshold));ctx.lineTo(right,signalY(threshold));ctx.stroke();ctx.setLineDash([]);
      ctx.textAlign='right';ctx.fillText(format(threshold),left-9,signalY(threshold)+4);
    }
    function line(values,y,color,dash=[],lineWidth=2,headValue=null){ctx.strokeStyle=color;ctx.lineWidth=lineWidth;ctx.setLineDash(dash);ctx.beginPath();let connected=false;values.forEach((value,i)=>{if(!Number.isFinite(value)){connected=false;return;}if(connected)ctx.lineTo(x(i),y(value));else ctx.moveTo(x(i),y(value));connected=true;});if(connected&&Number.isFinite(headValue))ctx.lineTo(x(values.length-1+frac),y(headValue));ctx.stroke();ctx.setLineDash([]);}
    ctx.save();ctx.beginPath();ctx.rect(left,0,width+6,rect.height);ctx.clip();ctx.lineJoin='round';
    // A soft fill under the price gives it weight over the forecast.
    const fill=ctx.createLinearGradient(0,top,0,priceBottom);fill.addColorStop(0,'rgba(165,180,252,.28)');fill.addColorStop(1,'rgba(165,180,252,0)');
    ctx.fillStyle=fill;ctx.beginPath();ctx.moveTo(x(0),priceBottom);rows.forEach((row,i)=>ctx.lineTo(x(i),priceY(row.Actual_Price)));
    if(head.price!=null)ctx.lineTo(x(rows.length-1+frac),priceY(head.price));
    ctx.lineTo(x(rows.length-1+frac),priceBottom);ctx.closePath();ctx.fill();
    line(forecasts,priceY,'#e8ecf8',[5,4],1.6,head.forecast);line(rows.map(row=>row.Actual_Price),priceY,'#a5b4fc',[],2,head.price);line(rows.map(row=>row.Custom_Signal),signalY,'#f5b54a',[],2,head.signal);
    ctx.restore();
    const inspected=pointer==null?rows.length-1:Math.min(rows.length-1,Math.round(Math.max(0,Math.min(1,pointer))*(slots-1)));
    // The marker follows the moving head while playing, or the pointer when hovering.
    const atHead=pointer==null, markerX=atHead?x(rows.length-1+frac):x(inspected);
    const row=rows[inspected];ctx.setLineDash([3,4]);ctx.strokeStyle='#c9d2ee';ctx.beginPath();ctx.moveTo(markerX,top);ctx.lineTo(markerX,bottom);ctx.stroke();ctx.setLineDash([]);
    const forecast=forecasts[inspected], markerForecast=atHead&&head.forecast!=null?head.forecast:forecast, markerPrice=atHead&&head.price!=null?head.price:row.Actual_Price;
    if(Number.isFinite(markerForecast)){ctx.fillStyle='#e8ecf8';ctx.beginPath();ctx.arc(markerX,priceY(markerForecast),3,0,Math.PI*2);ctx.fill();}
    ctx.fillStyle='#a5b4fc';ctx.beginPath();ctx.arc(markerX,priceY(markerPrice),3,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#9aa8cc';ctx.textAlign='left';ctx.fillText(rows[0].HourUTC.slice(5,16).replace('T',' '),left,rect.height-11);ctx.textAlign='right';ctx.fillText(rows.at(-1).HourUTC.slice(5,16).replace('T',' ')+' UTC',Math.min(right,Math.max(left+200,x(rows.length-1+frac))),rect.height-11);
    if(light)return;  // frame-by-frame redraws leave the text summary to the regular updates
    el('signalChartStatus').textContent=`${row.HourUTC.slice(0,16).replace('T',' ')} UTC · price ${format(row.Actual_Price)} DKK/MWh${Number.isFinite(forecast)?` · forecast ${format(forecast)} (error ${format(row.Actual_Price-forecast)})`:''} · signal ${format(row.Custom_Signal)} · ${positionName(row.Position||0)} · last ${rows.length} completed intervals`;
  }
  function render() {
    const shown=result.intervals.slice(0,replayCursor);
    // Results cover the chart window (e.g. the last 7 days) ending at the replay time.
    const windowKey=el('chartWindow').value, span=spanOf(windowKey), windowName=chartWindows.find(([key])=>key===windowKey)[1];
    const windowed=Number.isFinite(span)?shown.slice(-span):shown;
    const prop=!isBattery(result), s=ReplayMath.stats(windowed,result.settings.prop.initial_capital_dkk);
    renderReplay();
    el('replayWorkspace').hidden=false;
    el('labResults').hidden=false; el('labResults').classList.remove('stale'); el('labExport').disabled=false;
    el('labResultTitle').textContent=result.name;
    el('activeFormula').textContent=result.settings.signal==='formula'?result.settings.formula:result.settings.signal.replaceAll('_',' ');
    const longHigh=result.settings.direction==='buy_high';
    el('activeRule').textContent=`${longHigh?'Short':'Long'} ≤ ${format(result.settings.lower)} · ${longHigh?'Long':'Short'} ≥ ${format(result.settings.upper)} · Flat between thresholds`;
    el('labPeriod').textContent=`${prop ? 'Prop proxy' : 'Physical battery'} · ${result.period.start.slice(0,16)} to ${result.period.end.slice(0,16)} UTC · ${result.period.rows.toLocaleString('en-GB')} intervals · ${result.settings.signal === 'formula' ? result.settings.formula : result.settings.signal} · thresholds ${result.settings.lower} / ${result.settings.upper}`;
    el('labPnl').textContent=format(s.total_cashflow); el('labPnl').className=s.total_cashflow>=0?'positive':'negative';
    el('labDrawdown').textContent=format(s.max_drawdown); el('labActive').textContent=format(s.active_intervals);
    el('labWarmup').textContent=`${s.warmup_intervals} warm-up holds · fees ${format(s.total_fee_cost)} DKK`;
    el('labLastLabel').textContent=prop?'Ending equity · DKK':'Final stored energy · MWh';
    el('labLast').textContent=format(prop?(shown.at(-1)?.Equity_DKK??result.settings.prop.initial_capital_dkk):(shown.at(-1)?.State_Of_Charge_MWh??0));
    el('labLastNote').textContent='Whole test through replay time';
    const label=windowName[0].toUpperCase()+windowName.slice(1);
    el('labPnlNote').textContent=`${label}, after costs`; el('labDrawdownNote').textContent=label;
    renderRisk(windowed, label);
    renderRobustness();
    el('labWindow').textContent=windowed.length
      ? `Showing the ${windowName} through the replay time: ${windowed[0].HourUTC.slice(0,16).replace('T',' ')} – ${windowed.at(-1).HourUTC.slice(0,16).replace('T',' ')} UTC · ${windowed.length.toLocaleString('en-GB')} intervals. Change the chart window to switch period.`
      : 'No intervals completed yet.';
    const body=el('labRows'), otherBody=el('labOtherRows'); body.replaceChildren(); otherBody.replaceChildren();
    const fragment=document.createDocumentFragment(), otherFragment=document.createDocumentFragment();
    let visibleCount=0, otherCount=0;

    for (const row of windowed) {
      const tr=document.createElement('tr');
      const requested = prop ? ({charge:'long',discharge:'short',hold:'flat'}[row.Signal_Action] || row.Signal_Action) : row.Signal_Action;
      for(const value of [row.HourUTC.replace('T',' ').replace('.000Z',''),format(row.Custom_Signal),requested,row.Action,format(row.Cashflow),format(row.Cumulative_Cashflow)]) {
        const td=document.createElement('td'); td.textContent=value;
        if (tr.children.length === 2 || tr.children.length === 3) {
          if (value === 'charge' || value === 'short' || value === 'imbalance-close-short') td.className='negative';
          if (value === 'discharge' || value === 'long' || value === 'imbalance-close-long') td.className='positive';
        }
        tr.append(td);
      }
      const executed = prop ? ['long','short','exit','imbalance-close-long','imbalance-close-short'].includes(row.Action) : ['charge','discharge'].includes(row.Action) && Math.abs(row.Dispatch_MW)>0;
      if (executed) {fragment.append(tr); visibleCount++;} else {otherFragment.append(tr); otherCount++;}
    }
    body.append(fragment); otherBody.append(otherFragment);
    el('labLogCount').textContent=`${visibleCount} executed intervals.`;
    el('labOtherCount').textContent=`Show other intervals (${otherCount})`;
    el('labOtherIntervals').hidden=otherCount===0;
    el('labNoTrades').hidden=visibleCount!==0;
    draw();
    renderPortfolio();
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
  function renderRisk(rows,label) {
    let wins=0,active=0,gains=0,losses=0,turnover=0,gross=0,costs=0,previous=0;
    const hours=new Map();
    for(const row of rows){
      const cash=row.Cashflow||0,cost=row.Transaction_Cost||0,exposure=row.Position_MWh||0,dayEnd=Boolean(row.Is_Day_End);
      if(direction(row)){active++;if(cash>0)wins++;}
      if(cash>0)gains+=cash;else losses-=cash;
      if(isBattery(result))turnover+=Math.abs(row.Dispatch_MW||0)*0.25;
      else{turnover+=Math.abs(exposure-previous)+(dayEnd?Math.abs(exposure):0);previous=dayEnd?0:exposure;}
      costs+=cost;gross+=cash+cost;
      const hour=row.HourUTC.slice(0,13);hours.set(hour,(hours.get(hour)||0)+cash);
    }
    el('rkWin').textContent=active?`${format(wins/active*100)}%`:'—';
    el('rkPf').textContent=losses>0?format(gains/losses):'—';
    // Sharpe always covers the run's whole test period, not the chart window or the replay position: a
    // week of daily values is too few for a stable ratio.
    const daily=dailyPnl(result),sd=stdev(daily),mean=daily.reduce((a,b)=>a+b,0)/Math.max(1,daily.length);
    el('rkSharpe').textContent=daily.length>=3&&sd>0?format(mean/sd*Math.sqrt(365)):'—';
    el('rkSharpeNote').textContent=daily.length>=3?`Whole test period · ${daily.length} daily P&L values`:'Needs at least 3 complete days in the test';
    const hourly=[...hours.values()].sort((a,b)=>a-b),tail=Math.max(1,Math.ceil(hourly.length*.05));
    el('rkVar').textContent=hourly.length>=20?`${format(Math.max(0,-hourly[Math.floor(.05*(hourly.length-1))]))} / ${format(Math.max(0,-hourly.slice(0,tail).reduce((a,b)=>a+b,0)/tail))}`:'—';
    const rate=result.settings.prop?.transaction_cost_dkk_per_mwh??0,breakeven=turnover>0?gross/turnover:null;
    if(isBattery(result)){
      el('rkBreakeven').textContent='—';el('rkBreakeven').className='';
      el('rkBreakevenNote').textContent='Prop proxy only: battery fees are part of each charge and discharge';
      el('rkTurnover').textContent=format(turnover);el('rkCostNote').textContent=`Energy charged + discharged · ${label.toLowerCase()}`;
      return;
    }
    el('rkBreakeven').textContent=breakeven==null?'—':format(breakeven);
    el('rkBreakeven').className=breakeven==null?'':breakeven>rate?'positive':'negative';
    el('rkBreakevenNote').textContent=breakeven==null?'No trades in the window':breakeven>rate?`Now ${format(rate)} DKK/MWh · ${rate>0?`${format(breakeven/rate)}× headroom`:'no cost modeled'}`:`Above today’s ${format(rate)} DKK/MWh: costs eat the edge`;
    el('rkTurnover').textContent=format(turnover);
    el('rkCostNote').textContent=`Costs ${format(costs)} DKK · ${label.toLowerCase()}`;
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
  const optionText=(id,value)=>[...el(id).options].find(option=>option.value===value)?.textContent||value;
  // What a run tests, from its own settings (not the form, which may have been edited since).
  function describeRun(run) {
    const s=run.settings, prop=!isBattery(run), forecast=optionText('labForecast',s.forecast_col);
    const signal={formula:s.formula, forecast_change:`signal = forecast change over ${s.lookback} × 15 min`, forecast:'signal = forecast price',
      baseline_spread:'signal = forecast − hourly baseline', csv:'signal = uploaded CSV'}[s.signal]||s.signal;
    const buy=prop?'long':'charge', sell=prop?'short':'discharge', low=s.direction==='buy_low';
    const rule=`${signal} · ${low?buy:sell} if ≤ ${format(s.lower)} · ${low?sell:buy} if ≥ ${format(s.upper)}`;
    const meta=[prop?'Prop proxy':'Battery', optionText('labEvaluation',s.evaluation), s.signal==='csv'?null:`forecast: ${forecast}`,
      s.sizing&&s.sizing!=='fixed'?`${s.sizing} sizing up to ${format(s.max_multiplier)}×`:null].filter(Boolean).join(' · ');
    return {rule,meta};
  }
  function renderSubject() {
    el('rbSubject').hidden=!result; if(!result)return;
    const {rule,meta}=describeRun(result), index=runs.indexOf(result);
    el('rbSwatch').style.background=runColors[index]||'';
    el('rbSubjectName').textContent=`#${result.runId} ${result.name}`;
    el('rbSubjectRule').textContent=rule; el('rbSubjectMeta').textContent=meta;
  }
  function renderRobustness() {
    renderSubject();
    // Runs added by the book were never checked; check one when it is selected.
    if(result&&!result.robustness&&result.request){runRobustness(result);return;}
    const state=result?.robustness;
    if(state===robustShown)return; robustShown=state;
    el('rbBody').hidden=state?.status!=='ready';
    el('rbSigBlock').hidden=state?.status!=='ready'||!state.data.significance;
    if(!state){el('rbStatus').textContent='Waiting for a backtest.';return;}
    if(state.status==='loading'){el('rbStatus').textContent='Running robustness checks…';return;}
    if(state.status==='error'){el('rbStatus').textContent=`Robustness checks unavailable: ${state.message}`;return;}
    const {periods,grid}=state.data, settings=result.settings;
    el('rbStatus').textContent=runs.length>1?'These checks follow the run shown in the replay; pick another run there to test it.':'Checks for the run above.';
    const body=el('rbPeriods');body.replaceChildren();
    for(const key of ['earlier','test']){
      const period=periods[key],tr=document.createElement('tr'),label=document.createElement('td');
      label.textContent=period?.label||key;
      if(period&&!period.error){const small=document.createElement('small');small.textContent=` ${period.start.slice(5,10)} – ${period.end.slice(5,10)}`;small.className='rb-dates';label.append(small);}
      tr.append(label);
      const values=period?.error?[period.error,'','','','']:[period.days,format(period.total_cashflow),format(period.pnl_per_day),period.win_rate==null?'—':`${format(period.win_rate*100)}%`,format(period.max_drawdown)];
      values.forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if((i===1||i===2)&&!period?.error)td.className=period.total_cashflow>0?'positive':period.total_cashflow<0?'negative':'';if(period?.error&&i===0)td.colSpan=5;if(!(period?.error&&i>0))tr.append(td);});
      body.append(tr);
    }
    const early=periods.earlier,late=periods.test,earlyName=early?.label?.toLowerCase(),lateName=late?.label?.toLowerCase();
    el('rbVerdict').textContent=early?.error||late?.error?'One period could not be evaluated with this rule.'
      :late.pnl_per_day<=0?`Not profitable in the ${lateName} (${format(late.pnl_per_day)} DKK/day); the ${earlyName} made ${format(early.pnl_per_day)} DKK/day.`
      :early.pnl_per_day<=0?`Loses money in the ${earlyName} (${format(early.pnl_per_day)} DKK/day): the result in the ${lateName} may be specific to that period.`
      :`Profitable in both periods. The ${earlyName} (${early.days} days) earned ${format(early.pnl_per_day)} DKK/day, ${Math.round(early.pnl_per_day/late.pnl_per_day*100)}% of the rate in the ${lateName}.`;
    // Heatmap of P&L over nearby thresholds.
    const table=el('rbHeatmap');table.replaceChildren();
    const values=grid.pnl.flat().filter(v=>v!=null),maxAbs=Math.max(1,...values.map(Math.abs));
    const head=document.createElement('tr'),corner=document.createElement('th');corner.textContent='lower ↓ upper →';head.append(corner);
    grid.uppers.forEach(upper=>{const th=document.createElement('th');th.textContent=compact(upper);head.append(th);});
    const thead=document.createElement('thead');thead.append(head);const tbody=document.createElement('tbody');
    grid.lowers.forEach((lower,i)=>{
      const tr=document.createElement('tr'),th=document.createElement('th');th.textContent=compact(lower);tr.append(th);
      grid.pnl[i].forEach((value,j)=>{const td=document.createElement('td');td.textContent=value==null?'—':compact(value);
        if(value!=null)td.style.background=value>=0?`rgba(11,138,94,${.06+.34*Math.abs(value)/maxAbs})`:`rgba(207,46,91,${.06+.34*Math.abs(value)/maxAbs})`;
        if(i===2&&j===2){td.className='rb-self';td.title='Your rule';}tr.append(td);});
      tbody.append(tr);
    });
    table.append(thead,tbody);
    const centre=grid.pnl[2][2],neighbours=[];
    for(let i=1;i<=3;i++)for(let j=1;j<=3;j++)if(!(i===2&&j===2)&&grid.pnl[i][j]!=null)neighbours.push(grid.pnl[i][j]);
    const profitable=values.filter(v=>v>0).length,average=neighbours.reduce((a,b)=>a+b,0)/Math.max(1,neighbours.length);
    el('rbPlateau').textContent=centre>0&&neighbours.length
      ?`Thresholds one step away keep ${Math.round(average/centre*100)}% of your rule’s P&L on average; ${profitable} of ${values.length} settings in the grid are profitable.`
      :`${profitable} of ${values.length} settings in the grid are profitable.`;
    renderSignificance(state.data.significance);
  }
  // p-values for the run, plus a Bonferroni adjustment for how many rules were tried this session.
  function renderSignificance(sig) {
    const body=el('rbSig');body.replaceChildren();
    if(!sig)return;
    if(sig.error){el('rbSigVerdict').textContent=sig.error;return;}
    const tried=triedRules.size, pText=p=>p<0.001?'< 0.001':p.toFixed(3), pClass=p=>p<0.05?'p-strong':p<0.10?'p-weak':'p-none';
    const permutations=Boolean(sig.day_shuffle&&sig.timing_shift);
    const rows=[['Daily t-test','Mean daily P&L is zero',`${format(sig.mean_daily)} ± ${format(sig.sd_daily)} DKK/day over ${sig.days} days · t = ${format(sig.t_stat)}`,sig.p_daily]];
    if(permutations)rows.push(
      ['Day shuffle','Today’s forecast adds nothing beyond the typical daily price shape',`${format(sig.actual_gross)} DKK actual vs ${format(sig.day_shuffle.null_mean)} with another day’s positions`,sig.day_shuffle.p],
      ['Timing shift','Timing within the day does not matter',`${format(sig.actual_gross)} DKK actual vs ${format(sig.timing_shift.null_mean)} with positions shifted within the day`,sig.timing_shift.p]);
    if(tried>1)rows.push(['Multiple testing',`Best of ${tried} rules tried this session`,`Bonferroni: daily p × ${tried}`,Math.min(1,sig.p_daily*tried)]);
    for(const [test,hypothesis,evidence,p] of rows){
      const tr=document.createElement('tr');
      for(const value of [test,hypothesis,evidence,pText(p)]){const td=document.createElement('td');td.textContent=value;tr.append(td);}
      tr.lastChild.className=pClass(p);body.append(tr);
    }
    const p=sig.p_daily,shuffle=permutations?sig.day_shuffle.p:null;
    let verdict;
    if(!permutations)verdict=(p<0.05?'The mean daily P&L is significant at 5%.':`Not significant at 5% over ${sig.days} days, so chance cannot be ruled out.`
      +(sig.days_needed_80pct_power?` At the current daily Sharpe (${format(sig.daily_sharpe)}), about ${sig.days_needed_80pct_power} days of data would give an 80% chance of detecting the edge.`:''))
      +' The day-shuffle and timing-shift tests move positions between intervals, which a battery cannot do without breaking its state of charge, so they run for Prop proxy only.';
    else if(p<0.05&&shuffle<0.05)verdict='Significant at 5%: the mean P&L is positive, and the day-specific forecast adds value beyond the typical daily price shape.';
    else if(p<0.05)verdict='The mean P&L is significantly positive, but shuffling days keeps most of it: the edge is mainly the typical daily price shape, not day-specific forecast skill.';
    else verdict=`Not significant at 5% over ${sig.days} days, so chance cannot be ruled out.`
      +(sig.days_needed_80pct_power?` At the current daily Sharpe (${format(sig.daily_sharpe)}), about ${sig.days_needed_80pct_power} days of data would give an 80% chance of detecting the edge.`:'')
      +(shuffle>=0.05&&sig.actual_gross>0?' Shuffling days keeps most of the P&L, so much of it is the typical daily price shape.':'');
    if(tried>1&&p<0.05&&p*tried>=0.05)verdict+=` After adjusting for the ${tried} rules tried this session, it is no longer significant.`;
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
    const costRate=members[0].settings.prop.transaction_cost_dkk_per_mwh;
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
      const turnover=Math.abs(net-previous)+(dayEnd?Math.abs(net):0), cost=turnover*costRate;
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
    return book;
  }
  function sum(values,from,to){let total=0;for(let i=from;i<to;i++)total+=values[i];return total;}
  function renderPortfolio() {
    const battery=isBattery(runs[0]), first=runs[0]?.intervals[0];
    const ready=runs.length>=2&&(battery?first?.Dispatch_MW!==undefined&&Boolean(runs[0].settings.battery)
      :first?.Position_MWh!==undefined&&first?.Is_Day_End!==undefined);
    el('pfEmpty').textContent='Run at least two strategies (press two cards in the library) to build a portfolio.';
    el('pfIntro').textContent=battery
      ?'One shared battery runs the whole book: each run’s charge and discharge requests are added up per 15-minute interval, so opposite requests cancel before fees and losses. The battery then executes the net request within its power and state-of-charge limits. Results follow the chart window.'
      :'Positions from the selected runs are added up per 15-minute interval, so opposite trades cancel before costs. The book is re-simulated with the same rules: next day-ahead move, imbalance close at day end, costs on every MWh change. Results follow the chart window.';
    el('pfCapLabel').textContent=battery?'Power cap · MW':'Net cap · MWh';
    el('pfExposureLabel').textContent=battery?'Net dispatch · avg / max':'Net exposure · avg / max';
    el('pfSavedLabel').textContent=battery?'Fees avoided · one battery':'Costs saved by netting';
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
        if(current<0){const custom=document.createElement('option');custom.value='';custom.textContent=`#${run.runId} ${run.name}`;picker.append(custom);}
        presets.forEach((p,j)=>{const option=document.createElement('option');option.value=String(j);option.textContent=p.name;option.disabled=Boolean(p.sizing)&&isBattery(run);picker.append(option);});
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
    el('pfWeightHead').textContent=rolling?'Weight × · now':'Weight ×';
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
    const label=windowName[0].toUpperCase()+windowName.slice(1);
    el('pfPnl').textContent=format(pnl);el('pfPnl').className=pnl>0?'positive':pnl<0?'negative':'';
    el('pfPnlNote').textContent=`${label}, netted, after costs${rolling?` · ${format(sum(book.equal,from,to))} with equal weights`:''}`;
    el('pfStandalone').textContent=format(standalone);el('pfStandalone').className=standalone>0?'positive':standalone<0?'negative':'';
    el('pfSaved').textContent=format(saved);
    el('pfTurnover').textContent=`${format(sum(book.netTurnover,from,to))} MWh ${battery?'dispatched':'traded'} vs ${format(sum(book.grossTurnover,from,to))} separately${battery?' (netting plus energy one battery could not deliver)':''}`;
    el('pfDrawdown').textContent=format(drawdown);
    el('pfExposure').textContent=to>from?`${compact(exposureSum/(to-from))} / ${compact(exposureMax)} ${battery?'MW':'MWh'}`:'—';
    el('pfLimits').textContent=`Cap hit ${book.capped}× · loss limit ${battery?'idle':'flat'} ${book.riskOff}× (whole test)`;
    // Diversification and correlation use hourly P&L over the whole test.
    const hourly=members.map(hourlyPnl), w=weightAt(weights,path), length=members[0].intervals.length;
    const average=members.map((_,i)=>{let total=0;for(let t=0;t<length;t++)total+=w(t,i);return total/length;});
    const hours=new Map();
    members.forEach((run,i)=>run.intervals.forEach((row,t)=>{const hour=row.HourUTC.slice(0,13);hours.set(hour,(hours.get(hour)||0)+w(t,i)*row.Cashflow);}));
    const combined=[...hours.values()], bookSigma=stdev(combined), weightedSigma=sigmas.reduce((total,sigma,i)=>total+average[i]*sigma,0);
    el('pfDiversification').textContent=members.length>1&&bookSigma>0?`${format(weightedSigma/bookSigma)}×`:'—';
    const table=el('pfCorr');table.replaceChildren();
    const head=document.createElement('tr');head.append(document.createElement('th'));
    members.forEach(run=>{const th=document.createElement('th');th.textContent=`#${run.runId}`;th.style.color=runColors[runs.indexOf(run)];head.append(th);});
    const thead=document.createElement('thead');thead.append(head);const tbody=document.createElement('tbody');
    members.forEach((run,i)=>{
      const tr=document.createElement('tr'),name=document.createElement('td');name.textContent=`#${run.runId} ${run.name}`;name.style.color=runColors[runs.indexOf(run)];tr.append(name);
      members.forEach((_,j)=>{const td=document.createElement('td'),value=i===j?1:correlation(hourly[i],hourly[j]);td.textContent=value==null?'—':format(value);
        if(value!=null&&i!==j)td.style.background=value>=0?`rgba(165,180,252,${Math.min(.5,Math.abs(value)*.5)})`:`rgba(79,224,176,${Math.min(.5,Math.abs(value)*.5)})`;tr.append(td);});
      tbody.append(tr);
    });
    table.append(thead,tbody);
    const inSample=`Inverse-volatility weights, σ, correlation and the diversification ratio use the whole test (in-sample) on ${combined.length} hourly observations, so treat them as illustrative.`
      +(rolling?` Rolling performance sets each day’s weights from the previous ${path.window} days only: a run’s share of the profit (losses count as zero), tilted ${Math.round(rollingSettings().tilt*100)}% of the way from equal weights towards that share and capped at ${format(rollingSettings().cap)}×; the first ${path.window} days, and windows where no run made money, use equal weights. It adds to recent winners and cuts recent losers, which helps while winners persist and hurts when leadership rotates, so compare it with the equal-weight book.`:'');
    if(battery){
      const spec=members[0].settings.battery, batteries=new Set(members.map(run=>JSON.stringify(run.settings.battery)));
      el('pfNotes').textContent=`Weights scale each run’s MW requests. The book has one battery (${format(spec.capacity_mwh)} MWh, ${format(spec.power_mw)} MW), so when the weighted requests add up to more than its power or state of charge allows, it delivers less than the runs did on their own: the sum of stand-alone runs assumes one battery per run. ${inSample}${batteries.size>1?' Runs use different battery settings; the book uses the first included run’s.':''} Negative correlation (green) diversifies; positive (blue) concentrates.`;
    }else{
      const costs=new Set(members.map(run=>run.settings.prop.transaction_cost_dkk_per_mwh));
      el('pfNotes').textContent=`Weights scale each run’s MWh. ${inSample}${costs.size>1?' Runs use different transaction costs; the book uses the first included run’s rate.':''} Negative correlation (green) diversifies; positive (blue) concentrates.`;
    }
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
    ctx.fillStyle='rgba(83,58,253,.14)';ctx.fillRect(x(from),top,Math.max(1,x(Math.max(from,to-1))-x(from)),bottom-top);
    ctx.setLineDash([3,4]);ctx.strokeStyle='#33416f';ctx.beginPath();ctx.moveTo(left,y(1));ctx.lineTo(right,y(1));ctx.stroke();ctx.setLineDash([]);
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
    ends.forEach(end=>{ctx.fillStyle=runColors[runs.indexOf(end.run)];ctx.fillRect(right+6,end.y-shift-5,6,6);ctx.fillStyle='#e8ecf8';ctx.fillText(`#${end.run.runId} ${format(end.value)}×`,right+16,end.y-shift+2);});
  }
  // ---- Book slots: five starter strategies when the book comes into view, each replaceable from its row ----
  const starterBook=['Cheapest 20% / priciest 20%','Forecast momentum','Night long, evening short','Daily z-score reversion','Power vs gas'];
  let bookVisible=false,filling=false;
  new IntersectionObserver(entries=>{bookVisible=entries.some(entry=>entry.isIntersecting);if(bookVisible)maybeFillBook();},{rootMargin:'300px 0px'}).observe(el('portfolio'));
  function presetPayload(p) {
    const payload={...request(),name:p.name,signal:p.signal||'formula',formula:p.formula||'signal = -wind',lookback:p.lookback||4,
      direction:p.direction,lower:p.lower,upper:p.upper,forecast_col:p.forecast||'Prediction',sizing:p.sizing||'fixed',fundamental_records:null,signal_records:null};
    delete payload.outer_lower;delete payload.outer_upper;delete payload.max_multiplier;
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
        fillStatus.textContent=`Loading starter strategies for the book… ${i+1} / ${missing.length}`;
        const data=await runPreset(presets.find(p=>p.name===name));
        if(result?.trading_setup!==setup)break;  // the setup was switched while loading
        insertRun(data,{makeCurrent:false});
        if(result)render();
      }
      fillStatus.hidden=true;
    }catch(error){fillStatus.textContent=`Starter strategies could not load: ${error.message}`;}
    finally{filling=false;}
  }
  async function replaceSlot(slot,p,picker) {
    if(!p)return;
    picker.disabled=true;const fillStatus=el('pfFillStatus');fillStatus.hidden=false;fillStatus.textContent=`Running ${p.name} for slot ${slot+1}…`;
    try{
      const data=await runPreset(p);
      if(!insertRun(data,{makeCurrent:false,slot})){fillStatus.textContent=`${p.name} is already in the book.`;portfolio.rowsKey='';render();return;}
      fillStatus.hidden=true;portfolio.rowsKey='';render();
    }catch(error){fillStatus.textContent=`Could not run ${p.name}: ${error.message}`;portfolio.rowsKey='';render();}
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
    if(!state||state.status==='idle'){status.textContent='Include at least two runs with a weight above 0 to test the book.';return;}
    const tested=`Testing the book: ${state.names.join(' + ').replace(' + rolling weights',' · rolling weights')}`;
    if(state.status==='loading'){status.textContent=`${tested} · updating…`;return;}
    if(state.status==='error'){status.textContent=`${tested} · unavailable: ${state.message}`;return;}
    const {periods,significance:sig}=state.data;
    status.textContent=`${tested} · netted${state.data.trading_setup==='battery'?' into one shared battery':''} with the cap and loss limit above, recomputed on every change`;
    const row=(cells,classes=[])=>{const tr=document.createElement('tr');cells.forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if(classes[i])td.className=classes[i];tr.append(td);});return tr;};
    for(const key of ['earlier','test']){
      const p=periods[key],sign=p.total_cashflow>0?'positive':p.total_cashflow<0?'negative':'';
      periodsBody.append(row([`${p.label} ${p.start.slice(5,10)} – ${p.end.slice(5,10)}`,p.days,format(p.total_cashflow),format(p.pnl_per_day),p.win_rate==null?'—':`${format(p.win_rate*100)}%`,format(p.max_drawdown)],['',  '',sign,sign,'','']));
    }
    if(sig&&!sig.error){
      for(const [name,evidence,p] of [
        ['Daily t-test',`${format(sig.mean_daily)} ± ${format(sig.sd_daily)} DKK/day over ${sig.days} days`,sig.p_daily],
        ...(sig.day_shuffle&&sig.timing_shift?[
          ['Day shuffle',`${format(sig.actual_gross)} actual vs ${format(sig.day_shuffle.null_mean)} with another day’s positions`,sig.day_shuffle.p],
          ['Timing shift',`${format(sig.actual_gross)} actual vs ${format(sig.timing_shift.null_mean)} shifted within the day`,sig.timing_shift.p]]:[]),
      ])sigBody.append(row([name,evidence,pValueText(p)],['','',pValueClass(p)]));
    }
    const early=periods.earlier,late=periods.test;
    const both=early.pnl_per_day>0&&late.pnl_per_day>0;
    el('pfRobustVerdict').textContent=(both?`The book is profitable in both periods (${format(early.pnl_per_day)} and ${format(late.pnl_per_day)} DKK/day). `
      :`The book is not profitable in both periods (${format(early.pnl_per_day)} and ${format(late.pnl_per_day)} DKK/day). `)
      +(sig&&!sig.error?(sig.p_daily<0.05?'Its mean daily P&L is significant at 5%':'Its mean daily P&L is not significant at 5%')
      +(!sig.day_shuffle?' (permutation tests run for Prop proxy only).':sig.day_shuffle.p<0.05?', and the day-specific forecasts add value beyond the daily price shape.':'; shuffling days keeps most of it, so the edge is mainly the daily price shape.'):'')
      +(late.equal_weight_cashflow==null?'':` With equal weights the same book made ${format(early.equal_weight_cashflow)} DKK in the earlier period and ${format(late.equal_weight_cashflow)} in the test period, against ${format(early.total_cashflow)} and ${format(late.total_cashflow)} with rolling weights.`);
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
    ctx.fillStyle='rgba(83,58,253,.14)';ctx.fillRect(x(from),top,Math.max(1,x(Math.max(from,to-1))-x(from)),bottom-top);
    ctx.setLineDash([3,4]);ctx.strokeStyle='#33416f';ctx.beginPath();ctx.moveTo(left,y(0));ctx.lineTo(right,y(0));ctx.stroke();ctx.setLineDash([]);
    const path=(series,color,dash)=>{ctx.lineJoin='round';ctx.strokeStyle=color;ctx.lineWidth=dash.length?1.5:2.2;ctx.setLineDash(dash);ctx.beginPath();series.forEach((value,i)=>i?ctx.lineTo(x(i),y(value)):ctx.moveTo(x(i),y(value)));ctx.stroke();ctx.setLineDash([]);};
    path(sumCum,'#a5b4fc',[5,4]);if(equalCum.length)path(equalCum,'#e8ecf8',[2,3]);path(bookCum,'#4fe0b0',[]);
    const maxNet=Math.max(1,...book.net.map(Math.abs)),mid=(barTop+bottom)/2,barWidth=Math.max(1,width/n);
    for(let t=0;t<to;t++){const h=book.net[t]/maxNet*(bottom-barTop)/2;if(!h)continue;ctx.fillStyle=h>0?'rgba(79,224,176,.55)':'rgba(255,143,171,.55)';ctx.fillRect(x(t),h>0?mid-h:mid,barWidth,Math.abs(h));}
    ctx.fillStyle='#9aa8cc';ctx.textAlign='left';
    ctx.fillText(compact(hi),right+8,top+8);ctx.fillText(compact(lo),right+8,lineBottom);ctx.fillText(`±${compact(maxNet)} ${book.soc?'MW':'MWh'}`,right+8,mid+4);
  }
  ['pfWeighting','pfCap','pfLoss','pfRollWindow','pfRollTilt','pfRollCap'].forEach(id=>el(id).addEventListener('input',()=>{if(result)renderPortfolio();}));
  // Enter in a portfolio input must not submit the backtest form.
  el('portfolio').addEventListener('keydown',event=>{if(event.key==='Enter'&&event.target.matches('input'))event.preventDefault();});
  el('labForm').addEventListener('submit',async event=>{
    event.preventDefault(); if(busy || readingFile)return;
    let payload; try{payload=request();}catch(error){status(error.message,true);return;}
    let autoplay=false; pauseReplay(); busy=true; el('labForm').setAttribute('aria-busy','true');
    el('labForm').querySelectorAll('input,select,textarea,button').forEach(input=>{input.disabled=true;});
    status('Running backtest…'); el('labRun').textContent='Running…';
    try {
      const response=await fetch('/api/custom-strategy',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(60000)});
      const data=await response.json();
      if(!response.ok)throw new Error(Array.isArray(data.detail)?data.detail.map(item=>item.msg).join(' '):(data.detail || `Backtest failed (${response.status}).`));
      data.request=payload; addRun(data); render(); runRobustness(data); status('Compiled — the shaded columns are where the rule holds a position.');
      el('replayLaunchStatus').hidden=true;
      if(initialReplay){initialReplay=false;autoplay=true;}
    }catch(error){status(error.message,true);if(!result){el('replayLaunchStatus').hidden=false;el('replayLaunchStatus').textContent='Replay could not load: '+error.message+' Adjust the formula below and press Run backtest.';}initialReplay=false;}
    finally{busy=false;el('labForm').removeAttribute('aria-busy');el('labRun').textContent='Run backtest';el('labForm').querySelectorAll('input,select,textarea,button').forEach(input=>{input.disabled=false;});updateFields();if(autoplay)playWhenVisible();}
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
  el('labSave').addEventListener('click',()=>{
    try{localStorage.setItem('power-trader-custom-rules-v1',JSON.stringify(Object.fromEntries(fields.map(id=>[id,el(id).value]))));status('Rules saved on this device. CSV files are not saved.');}catch{status('Browser storage is unavailable.',true);}
  });
  el('labLoad').addEventListener('click',()=>{
    try{const saved=JSON.parse(localStorage.getItem('power-trader-custom-rules-v1'));if(!saved)throw new Error('No saved rules on this device.');for(const id of fields)if(typeof saved[id]==='string')el(id).value=saved[id];fundamentals=null;el('labFundamentals').value='';el('labFundamentalStatus').textContent='Upload fundamentals again if your formula needs them.';records=null;el('labCsv').value='';el('labCsvStatus').textContent='No file loaded.';updateFields();dirty();status('Rules loaded. Upload your CSV again if needed, then run the test.');}catch(error){status(error.message,true);}
  });
  el('labFundamentals').addEventListener('change', async () => {
    fundamentals = null; dirty(); const file = el('labFundamentals').files[0];
    if (!file) {el('labFundamentalStatus').textContent='Using saved forecasts only.'; return;}
    readingFile=true; el('labRun').disabled=true;
    try {
      if(file.size>2000000) throw new Error('CSV must be smaller than 2 MB.');
      fundamentals=parseCsv(await file.text(),true);
      el('labFundamentalStatus').textContent=`${fundamentals.length.toLocaleString('en-GB')} rows loaded: ${Object.keys(fundamentals[0]).filter(key=>key!=='HourUTC').join(', ')}.`;
      status('Fundamentals loaded. Run to check timestamp coverage.');
    } catch(error) {el('labFundamentalStatus').textContent=error.message;status(error.message,true);}
    finally {readingFile=false;el('labRun').disabled=false;}
  });
  el('labFundamentalTemplate').addEventListener('click', async () => {
    try {
      const response=await fetch('/api/results');if(!response.ok)throw new Error('Could not load timestamps.');
      const data=await response.json();
      download('fundamentals-template.csv','HourUTC,outages\n'+data.prices.map(row=>`${row.HourUTC},`).join('\n'));
      status('Template downloaded. Fill outages in MW; blank cells are not zero.');
    } catch(error) {status(error.message,true);}
  });
  document.querySelectorAll('[data-variable]').forEach(button => button.addEventListener('click', () => {
    const editor=el('labFormula');
    editor.setRangeText(button.dataset.variable,editor.selectionStart,editor.selectionEnd,'end');
    editor.focus(); dirty();
  }));
  el('replayPlay').addEventListener('click',()=>{
    if(!result)return;
    if(replayTimer){pauseReplay();render();return;}
    if(replayCursor===result.intervals.length){replayCursor=0;render();}
    el('replayPlay').textContent='Pause';
    // Advance continuously: the chart is redrawn every frame, the heavier result panels a few times a second.
    replayFloat=replayCursor; let last=performance.now();
    const frame=now=>{
      if(!result){pauseReplay();return;}
      const total=result.intervals.length;
      replayFloat=Math.min(total,replayFloat+Number(el('replaySpeed').value)*Math.min(.1,(now-last)/1000)); last=now;
      const cursor=Math.floor(replayFloat), done=replayFloat>=total;
      if(done){pauseReplay();replayCursor=total;render();return;}
      if(cursor!==replayCursor&&now-lastHeavyRender>=125){replayCursor=cursor;lastHeavyRender=now;render();}
      else drawSignal(null,true);
      replayTimer=requestAnimationFrame(frame);
    };
    replayTimer=requestAnimationFrame(frame);
  });
  // The replay position bar only appears while the pointer or keyboard focus is on the graph or its controls
  // (its space stays reserved, so nothing moves). After a touch it stays for a few seconds.
  let scrubTimer=null, scrubHover=false;
  const scrubShow=()=>{clearTimeout(scrubTimer);el('replayCursor').classList.add('is-shown');};
  const scrubHide=delay=>{clearTimeout(scrubTimer);scrubTimer=setTimeout(()=>{
    if(!scrubHover&&document.activeElement!==el('replayCursor'))el('replayCursor').classList.remove('is-shown');},delay);};
  document.querySelectorAll('#replayWorkspace .sl-chart, #replayWorkspace .sl-legend, #replayWorkspace .replay-controls').forEach(zone=>{
    zone.addEventListener('pointerenter',event=>{scrubHover=event.pointerType==='mouse';scrubShow();});
    zone.addEventListener('pointerleave',event=>{scrubHover=false;scrubHide(event.pointerType==='mouse'?600:4000);});
    zone.addEventListener('pointerdown',()=>{scrubShow();if(!scrubHover)scrubHide(4000);});
    zone.addEventListener('focusin',scrubShow);
    zone.addEventListener('focusout',()=>scrubHide(600));
  });
  el('replayCursor').addEventListener('input',()=>{scrubShow();if(!scrubHover)scrubHide(4000);});
  el('replayStep').addEventListener('click',()=>{if(!result)return;pauseReplay();replayCursor=Math.min(result.intervals.length,replayCursor+1);render();});
  el('replayReset').addEventListener('click',()=>{if(!result)return;pauseReplay();replayCursor=0;render();});
  el('replayEnd').addEventListener('click',()=>{if(!result)return;pauseReplay();replayCursor=result.intervals.length;render();});
  el('replayCursor').addEventListener('input',()=>{if(!result)return;pauseReplay();replayCursor=Number(el('replayCursor').value);render();});
  el('replayRun').addEventListener('change',()=>{if(!runs.length)return;pauseReplay();result=runs.find(run=>run.runId===el('replayRun').value);render();status('Viewing a completed run. Edit the form and run again to add a comparison.');});
  el('latestLoad').addEventListener('click',async()=>{
    el('latestLoad').disabled=true;el('latestStatus').textContent='Fetching published DK1 prices...';
    try{
      const response=await fetch('/api/latest-dk1-prices',{signal:AbortSignal.timeout(25000)}), data=await response.json();
      if(!response.ok)throw new Error(data.detail||'Price service unavailable.');
      el('latestRows').replaceChildren();
      const dates=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Copenhagen',dateStyle:'short',timeStyle:'short'});
      for(const row of data.rows){const tr=document.createElement('tr');for(const value of [dates.format(new Date(row.time_utc)),format(row.price_dkk_mwh)]){const td=document.createElement('td');td.textContent=value;tr.append(td);}el('latestRows').append(tr);}
      el('latestStatus').textContent=`${data.rows.length} published intervals. Retrieved ${dates.format(new Date(data.fetched_at))} Copenhagen time.`;
    }catch(error){el('latestStatus').textContent=error.message;}finally{el('latestLoad').disabled=false;}
  });
  window.addEventListener('pagehide',pauseReplay);
  el('editSignal').addEventListener('click',()=>{
    pauseReplay();el('strategyEditor').open=true;el('strategyEditor').scrollIntoView({behavior:'auto',block:'start'});el('labLower').focus({preventScroll:true});
  });
  el('editSizing').addEventListener('click',()=>{
    pauseReplay();el('strategyEditor').open=true;el('strategyEditor').scrollIntoView({behavior:'auto',block:'start'});el('labSizing').focus({preventScroll:true});
  });
  el('chartWindow').addEventListener('change',()=>{if(result)render();});
  document.querySelectorAll('[data-setup]').forEach(button=>button.addEventListener('click',()=>{
    if(busy||readingFile||el('labSetup').value===button.dataset.setup)return;
    el('labSetup').value=button.dataset.setup;updateFields();dirty();initialReplay=true;el('labForm').requestSubmit();
  }));
  el('pfWeighting').addEventListener('change',()=>{if(result)renderPortfolio();});
  el('signalCanvas').addEventListener('mousemove',event=>{
    const bounds=el('signalCanvas').getBoundingClientRect();drawSignal((event.clientX-bounds.left-65)/(bounds.width-81));
  });
  el('signalCanvas').addEventListener('mouseleave',()=>drawSignal());
  // The inline editor behaves like a one-line code cell: Enter runs it, Shift+Enter adds a line.
  el('labFormula').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();el('labForm').requestSubmit();}});
  window.addEventListener('resize',()=>{draw();if(result)renderPortfolio();}); buildFactors(); updateFields();
  fetch('/strategy-presets.json').then(response=>{if(!response.ok)throw new Error(`HTTP ${response.status}`);return response.json();})
    .then(list=>{presets.push(...list);buildLibrary();applyPreset(presets.find(p=>p.name==='Forecast momentum'));})  // the lab opens on this rule
    .catch(error=>{status(`Ready-made strategies could not load (${error.message}); write a rule below instead.`,true);el('labForm').requestSubmit();});
})();
