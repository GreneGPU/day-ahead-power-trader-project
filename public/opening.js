// Opening scene: a wind farm at sea drawn in text characters. The blades follow the live wind reading.
(() => {
  const canvas=document.getElementById('openingScene'),note=document.getElementById('openingWind'),button=document.getElementById('openingPause');
  if(!canvas)return;
  const c=canvas.getContext('2d'),SIZE=13,ROW=14,FRAME=1000/20;
  const INK='#e4e4df',FAR='#878b93',SEA='#4d6c98',CREST='#8db3e8',AIR='#3a3e47';
  // x and hub height as shares of the scene, blade length in pixels, and the blade's starting angle.
  const WIDE=[{x:.57,hub:.51,blade:62,turn:.4},{x:.93,hub:.47,blade:74,turn:1.5},{x:.755,hub:.32,blade:150,turn:.9,near:true}];
  const NARROW=[{x:.17,hub:.42,blade:50,turn:.4},{x:.87,hub:.45,blade:44,turn:1.5},{x:.53,hub:.36,blade:98,turn:.9,near:true}];
  let width,height,columns,rows,cell,layers,sea,time=40,blown=20,turned=18,beside=true,speed=.45,last=0,frame=0,visible=true;
  let paused=matchMedia('(prefers-reduced-motion: reduce)').matches;

  function resize(){
    const box=canvas.getBoundingClientRect(),scale=devicePixelRatio||1;
    beside=matchMedia('(min-width:1001px)').matches;width=box.width;height=box.height;canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
    c.setTransform(scale,0,0,scale,0,0);c.font=`${SIZE}px Consolas,ui-monospace,SFMono-Regular,Menlo,monospace`;c.textBaseline='top';
    cell=c.measureText('M').width;columns=Math.ceil(width/cell);rows=Math.ceil(height/ROW);sea=Math.round(rows*.76);
    draw();
  }
  // Each colour is its own grid of characters. A later mark takes the place of an earlier one.
  function put(colour,column,row,mark){
    if(column<0||row<0||column>=columns||row>=rows)return;
    for(const name in layers)layers[name][row][column]=' ';
    layers[colour][row][column]=mark;
  }
  function line(colour,x0,y0,angle,from,to){
    const dx=Math.cos(angle),dy=Math.sin(angle),slope=Math.abs(dy/(dx||1e-6));
    for(let r=from;r<=to;r+=3){
      const x=(x0+dx*r)/cell,y=(y0+dy*r)/ROW,part=y-Math.floor(y);
      const mark=slope<.5?(part<.3?"'":part<.7?'-':'_'):slope>3.2?'|':dx*dy>0?'\\':'/';
      put(colour,Math.floor(x),Math.floor(y),mark);
    }
  }
  function turbine({x,hub,blade,turn,near}){
    const colour=near?INK:FAR,column=Math.round(x*columns),row=Math.round(hub*rows),centreX=(column+.5)*cell,centreY=(row+.5)*ROW;
    const foot=sea+(near?3:0);
    for(let y=row+1;y<=foot;y++){
      if(near&&y>row+(foot-row)*.4){put(colour,column-1,y,'|');put(colour,column,y,' ');put(colour,column+1,y,'|')}  // the tower is wider at its foot
      else put(colour,column,y,'|');
    }
    for(let i=0;i<3;i++){
      const angle=turn+turned*(near?1:1.35)+i*Math.PI*2/3;
      line(colour,centreX,centreY,angle,cell,blade);
      if(near)line(colour,centreX-Math.sin(angle)*cell,centreY+Math.cos(angle)*cell,angle,cell*2,blade*.5);  // blades are wider near the hub
    }
    put(colour,column,row,near?'O':'o');
  }
  function draw(){
    const blank=()=>Array.from({length:rows},()=>Array(columns).fill(' '));
    layers={[AIR]:blank(),[SEA]:blank(),[CREST]:blank(),[FAR]:blank(),[INK]:blank()};
    // Short streaks of wind. On a wide screen they stay clear of the text on the left.
    const from=width<700||!beside?0:Math.round(columns*.52),span=columns-from+12;
    for(let i=0;i<9;i++){
      const row=1+Math.floor((i*.618%1)*(sea-3)),length=3+i%4,start=from+Math.floor((i*.382%1*span+blown*(7+i%4*3))%span)-length;
      for(let k=0;k<length;k++)if(start+k>=from)put(AIR,start+k,row,'-');
    }
    // Waves get longer and rougher towards the viewer.
    for(let row=sea;row<rows;row++){
      const depth=(row-sea+1)/(rows-sea),wide=.42-.3*depth;
      for(let column=0;column<columns;column++){
        const swell=Math.sin(column*wide+row*2.1+time*.9)+.7*Math.sin(column*wide*.43-row*1.3+time*.55)+.5*Math.sin(column*.071+row*.6-time*.3);
        if(row===sea)put(SEA,column,row,swell>.2?'~':'-');
        else if(swell>1.25)put(CREST,column,row,depth>.45?'=':'~');
        else if(swell>.55)put(SEA,column,row,'~');
        else if(swell>-.25)put(SEA,column,row,'-');
        else if(swell>-.8)put(SEA,column,row,'.');
      }
    }
    (width<700?NARROW:WIDE).forEach(turbine);
    c.clearRect(0,0,width,height);
    for(const colour in layers){c.fillStyle=colour;layers[colour].forEach((marks,row)=>{const text=marks.join('');if(text.trim())c.fillText(text,0,row*ROW)})}
  }
  function step(now){
    frame=0;if(paused||!visible||document.hidden)return;
    if(now-last>=FRAME){const passed=Math.min(.1,(now-last)/1000);time+=passed;blown+=passed*speed;turned+=passed*speed;last=now;draw()}
    frame=requestAnimationFrame(step);
  }
  function play(){if(!frame&&!paused&&visible&&!document.hidden){last=performance.now();frame=requestAnimationFrame(step)}}
  function label(){button.textContent=paused?'Play':'Pause';button.setAttribute('aria-label',`${button.textContent} the moving scene`)}

  button.addEventListener('click',()=>{paused=!paused;label();play()});
  document.addEventListener('visibilitychange',play);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;play()}).observe(canvas);
  new ResizeObserver(resize).observe(canvas);
  // story.js sends the wind reading it already fetched for the map. 5,000 MW or more gives the fastest blades.
  document.addEventListener('wind-now',({detail})=>{
    speed=.15+Math.min(1,detail/5000)*1.05;
    note.textContent=`Wind power in western Denmark right now: ${new Intl.NumberFormat('en-GB',{maximumFractionDigits:0}).format(detail)} MW. More wind, faster blades.`;
    note.hidden=false;if(paused)draw();
  });
  label();button.hidden=false;play();
})();
