"""Plane review controls embedded in the standalone report."""

PLANE_JS = r"""
/* Shared plane inspector for the cohort viewer and self-contained case reports. */
const PlaneReview = (() => {
  const metrics=[
    ['flowrate_signed_mL_s','Flow','mL/s'],['effective_area_mm2','Effective area','mm²'],
    ['meanv_signed_cm_s_t','Mean velocity','cm/s'],['peakv_cm_s_t','Peak speed','cm/s'],
    ['wss_wall_mean_Pa_t','Mean WSS','Pa'],['wss_wall_peak_Pa_t','Peak WSS','Pa'],
    ['tke_mean_J_m3_t','Mean TKE','J/m³'],['tke_peak_J_m3_t','Peak TKE','J/m³'],
    ['wss_wall_p95_Pa_t','WSS P95','Pa'],['tke_p95_J_m3_t','TKE P95','J/m³'],
    ['relative_pressure_mean_Pa_t','Relative pressure','Pa'],['pressure_gradient_mag_mean_Pa_m_t','Pressure gradient','Pa/m']
  ];
  const fmt=(x,d=2)=>Number.isFinite(x)?Number(x.toFixed(d)).toLocaleString('en-US'):'—';
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  // Trace directed cell edges clockwise in image coordinates; at a diagonal
  // contact turn right so disconnected islands keep separate rings.
  function contourPaths(mask,size){
    const stride=size+1,edges=new Map(),delta=[1,stride,-1,-stride];
    const inside=(x,y)=>{
      if(x<0||y<0||x>=size||y>=size)return false;
      const i=y*size+x;return ((mask[i>>2]>>(2*(i%4)))&3)!==0;
    };
    const edge=(p,d)=>edges.set(p,(edges.get(p)||0)|(1<<d));
    for(let y=0;y<size;y++)for(let x=0;x<size;x++){
      if(!inside(x,y))continue;
      const p=y*stride+x;
      if(!inside(x,y-1))edge(p,0);
      if(!inside(x+1,y))edge(p+1,1);
      if(!inside(x,y+1))edge(p+stride+1,2);
      if(!inside(x-1,y))edge(p+stride,3);
    }
    const raw=new Path2D(),smooth=new Path2D(),radius=7;
    const weights=Array.from({length:2*radius+1},(_,i)=>Math.exp(-.5*((i-radius)/2.8)**2));
    const total=weights.reduce((a,b)=>a+b,0);
    const area=pts=>pts.reduce((sum,p,i)=>{const q=pts[(i+1)%pts.length];return sum+p[0]*q[1]-q[0]*p[1];},0);
    function append(path,pts){
      path.moveTo(...pts[0]);for(let i=1;i<pts.length;i++)path.lineTo(...pts[i]);path.closePath();
    }
    while(edges.size){
      const start=edges.keys().next().value,ring=[];let p=start,d=0;
      while(!(edges.get(p)&(1<<d)))d++;
      do{
        ring.push([p%stride,Math.floor(p/stride)]);
        const left=edges.get(p)&~(1<<d);if(left)edges.set(p,left);else edges.delete(p);
        p+=delta[d];if(p===start)break;
        const choices=edges.get(p);
        d=[(d+1)%4,d,(d+3)%4,(d+2)%4].find(turn=>choices&(1<<turn));
      }while(d!==undefined);
      if(p!==start||ring.length<4)continue;
      append(raw,ring);
      const n=ring.length,rounded=ring.map(([x,y],i)=>{
        let dx=0,dy=0;
        for(let k=-radius;k<=radius;k++){const q=ring[((i+k)%n+n)%n],w=weights[k+radius]/total;dx+=(q[0]-x)*w;dy+=(q[1]-y)*w;}
        const factor=Math.min(1,1.8/(Math.hypot(dx,dy)||1));return [x+factor*dx,y+factor*dy];
      });
      // Keep small islands and holes legible when rounding would collapse them.
      const blend=area(rounded)/area(ring)>.88?1:.2;
      append(smooth,rounded.map((p,i)=>[ring[i][0]+blend*(p[0]-ring[i][0]),ring[i][1]+blend*(p[1]-ring[i][1])]));
    }
    return {raw,smooth};
  }
  function previewWhite(gray,windowed){
    if(!gray||windowed)return 255;
    const hist=new Uint32Array(256);for(const v of gray)hist[v]++;
    let count=0;for(let v=0;v<256;v++){count+=hist[v];if(count>=.99*gray.length)return Math.max(32,v);}
    return 255;
  }
  const defaultWidth=120,defaultLevel=65;
  function showSlice(canvas,data,overlay,rounded,width,level){
    const ctx=canvas.getContext('2d');
    if(!data){canvas.width=160;canvas.height=100;ctx.fillStyle='#15232a';ctx.fillRect(0,0,160,100);ctx.fillStyle='#c0cacf';ctx.font='9px sans-serif';ctx.textAlign='center';ctx.fillText('Contour unavailable',80,52);return;}
    const {size,gray,mask,white}=data,scale=3,low=level-width/2;
    if(!data.raster){data.raster=document.createElement('canvas');data.raster.width=data.raster.height=size;}
    const layer=data.raster.getContext('2d'),im=layer.createImageData(size,size);
    const lut=Uint8ClampedArray.from({length:256},(_,v)=>255*(100*v/white-low)/width);
    for(let i=0;i<size*size;i++){
      const v=gray?lut[gray[i]]:26,c=(mask[i>>2]>>(2*(i%4)))&3,drop=overlay&&c===2;
      im.data[4*i]=drop ? .38*v+157 : v;im.data[4*i+1]=drop ? .38*v+105 : v;im.data[4*i+2]=drop ? .38*v+27 : v;im.data[4*i+3]=255;
    }
    layer.putImageData(im,0,0);
    if(canvas.width!==size*scale||canvas.height!==size*scale)canvas.width=canvas.height=size*scale;
    ctx.setTransform(scale,0,0,scale,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(data.raster,0,0,size,size);
    ctx.strokeStyle='#69f8d7';ctx.lineWidth=.85;ctx.lineJoin='round';ctx.stroke(rounded?data.paths.smooth:data.paths.raw);
  }
  function waveform(canvas,values,t,unit){
    const w=560,h=110,pad=16;canvas.width=w;canvas.height=h;const ctx=canvas.getContext('2d'),finite=values.filter(Number.isFinite);
    ctx.clearRect(0,0,w,h);if(!finite.length)return;
    const lo=Math.min(0,...finite),hi=Math.max(...finite,lo+.01),x=i=>pad+(w-2*pad)*i/Math.max(1,values.length-1),y=v=>h-pad-(h-2*pad)*(v-lo)/(hi-lo);
    ctx.strokeStyle='#d2dfdc';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(pad,y(0));ctx.lineTo(w-pad,y(0));ctx.stroke();
    ctx.beginPath();ctx.moveTo(x(t),4);ctx.lineTo(x(t),h-4);ctx.stroke();
    ctx.beginPath();let started=false;values.forEach((v,i)=>{if(!Number.isFinite(v)){started=false;return;}if(started)ctx.lineTo(x(i),y(v));else ctx.moveTo(x(i),y(v));started=true;});ctx.strokeStyle='#126965';ctx.lineWidth=3;ctx.stroke();
    if(Number.isFinite(values[t])){ctx.beginPath();ctx.arc(x(t),y(values[t]),5,0,Math.PI*2);ctx.fillStyle='#104b48';ctx.fill();}
    canvas.setAttribute('aria-label','Recorded '+unit+' by phase, selected '+(t+1));
  }
  function create(host,onPhase){
    host.innerHTML='<div class="pr-slice"><canvas class="pr-image" aria-label="Measurement plane with ROI boundary"></canvas><div class="pr-slice-caption"><span class="pr-source"></span><label><input class="pr-mask" type="checkbox" checked> Noise mask</label><label><input class="pr-smooth" type="checkbox" checked> Smooth contour</label></div><details class="pr-window"><summary>Windowing <span></span></summary><label>Width <input class="pr-width" type="range" min="10" max="200" step="1" aria-label="Window width (%)"></label><label>Level <input class="pr-level" type="range" min="0" max="120" step="1" aria-label="Window level (%)"></label><button type="button">Reset window</button></details></div><div class="pr-phase"><label>Phase <output></output></label><input type="range" min="0" step="1" aria-label="Cardiac phase"></div><div class="pr-values"></div><p class="pr-impact"></p><div class="pr-curve"><select aria-label="Plotted measurement"></select><canvas></canvas></div>';
    const q=s=>host.querySelector(s),range=q('.pr-phase input'),check=q('.pr-mask'),selector=q('select'),chart=q('.pr-curve canvas');
    let lastKey=null,view=null,options=[],decodedKey=null,decoded=null;
    const rounded=q('.pr-smooth'),width=q('.pr-width'),level=q('.pr-level');
    function redraw(){
      q('.pr-window summary span').textContent='W '+width.value+'% · L '+level.value+'%';
      showSlice(q('.pr-image'),decoded,check.checked,rounded.checked,Number(width.value),Number(level.value));
    }
    function resetWindow(){width.value=defaultWidth;level.value=defaultLevel;redraw();}
    range.oninput=()=>onPhase(Number(range.value));width.oninput=level.oninput=check.onchange=rounded.onchange=redraw;
    q('.pr-window button').onclick=resetWindow;resetWindow();
    selector.onchange=()=>{if(view)waveform(chart,view.metric[selector.value]||[],view.t,options.find(x=>x[0]===selector.value)?.[2]||'');};
    chart.onclick=e=>{if(!view)return;const b=chart.getBoundingClientRect();onPhase(Math.max(0,Math.min(view.count-1,Math.round(((e.clientX-b.left)/b.width*560-16)/528*(view.count-1)))));};
    return function update(input){
      view=input;const {metric:m,t,count,key,slice}=view;
      if(key!==lastKey){
        const previous=selector.value;lastKey=key;
        options=metrics.filter(([k])=>Array.isArray(m[k])&&m[k].some(Number.isFinite));
        selector.replaceChildren(...options.map(([k,label,unit])=>new Option(label+' ('+unit+')',k)));
        if(options.some(x=>x[0]===previous))selector.value=previous;
        q('.pr-curve').hidden=!options.length;
      }
      const sliceKey=key+'/'+t;
      if(sliceKey!==decodedKey){
        decodedKey=sliceKey;decoded=null;
        if(slice?.mask){const mask=bytes(slice.mask),gray=slice.gray?bytes(slice.gray):null;
          decoded={size:slice.size,gray,mask,paths:contourPaths(mask,slice.size),white:previewWhite(gray,slice.windowed===true)};
        }
      }
      q('.pr-window').hidden=!decoded?.gray;rounded.disabled=!decoded;redraw();
      q('.pr-source').textContent=decoded?(slice.source||'PC-MRA')+' · ROI contour':'ROI contour';
      check.disabled=!decoded||m.noise_mask_applied!==true;
      q('output').textContent=count?(t+1)+' / '+count:'—';
      range.max=Math.max(0,count-1);range.value=t;range.disabled=count<=1;
      const values=q('.pr-values');values.replaceChildren();
      const val=(name,value,unit)=>{const cell=document.createElement('div'),label=document.createElement('span'),num=document.createElement('strong'),u=document.createElement('small');label.textContent=name;num.textContent=fmt(value);u.textContent=' '+unit;num.append(u);cell.append(label,num);values.append(cell);};
      for(const [field,label,unit] of metrics){if(options.some(x=>x[0]===field))val(label,m[field][t],unit);}
      for(const [field,label] of [['net_netflow_signed_mL_beat','Net volume'],['netflow_forward_mL_beat','Forward volume'],['netflow_reverse_mL_beat','Reverse volume']])if(Number.isFinite(m[field]))val(label,m[field],'mL/beat');
      for(const [field,label,unit] of metrics.slice(4)){const summary=field.replace(/_t$/,'');if(!Array.isArray(m[field])&&Number.isFinite(m[summary]))val(label+' · cycle',m[summary],unit);}
      const raw=m.roi_area_mm2?.[t],eff=m.effective_area_mm2?.[t],ev=m.noise_roi_support?.[t];
      const full=ev?.roi_mm2??raw,exc=ev?.excluded_mm2??(Number.isFinite(raw)&&Number.isFinite(eff)&&m.sample_valid_t?.[t]!==false?Math.max(0,raw-eff):null);
      q('.pr-impact').textContent=m.noise_mask_applied===false?'Noise mask off':full>0&&Number.isFinite(exc)&&m.noise_mask_applied===true?'Mask excluded '+fmt(exc)+' / '+fmt(full)+' mm² ('+fmt(100*exc/full,1)+'%)'+(Number.isInteger(ev?.excluded_cells)?' · '+ev.excluded_cells+' / '+ev.cells+' cells':''):'Mask impact unavailable';
      selector.onchange();
    };
  }
  return {create};
})();
"""

PLANE_CSS = """
.pr-slice{position:relative;background:#15232a;color:#e4f0f0;overflow:hidden;border-radius:6px}.pr-image{display:block;margin:auto;width:auto;height:clamp(155px,22vh,230px);max-width:100%;object-fit:contain;image-rendering:auto}.pr-slice-caption,.pr-phase{display:flex;align-items:center;gap:10px;justify-content:space-between}.pr-slice-caption{padding:5px 9px;color:#d3e2e0;background:#20343b;font-size:11px}.pr-slice-caption label{cursor:pointer;color:#ffca7c}.pr-phase{margin:12px 0;font-size:12px}.pr-phase input{min-width:0;flex:1;accent-color:#167b77}.pr-values{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-top:1px solid #d9e4e2}.pr-values div{padding:6px 2px;border-bottom:1px solid #d9e4e2}.pr-values span,.pr-values strong{display:block}.pr-values span{color:#53696e;font-size:11px}.pr-values strong{font-variant-numeric:tabular-nums;font-size:16px;color:#182f36}.pr-values small{font-size:10px;color:#52676c;font-weight:500}.pr-impact{font-size:12px;color:#425b61;margin:7px 0}.pr-curve select{font-size:12px;padding:3px 6px}.pr-curve canvas{display:block;width:100%;height:53px;cursor:crosshair}.pr-curve[hidden]{display:none}
.pr-slice-caption{flex-wrap:wrap}.pr-slice-caption .pr-smooth{accent-color:#52ac9f}.pr-window{padding:4px 9px;background:#20343b;color:#d3e2e0;font-size:11px}.pr-window summary{color:inherit;cursor:pointer}.pr-window summary span{float:right;color:#b7cbce;font-variant-numeric:tabular-nums}.pr-window label{display:flex;align-items:center;gap:6px;margin:4px 0}.pr-window input{flex:1;min-width:0;accent-color:#45a79f}.pr-window button{padding:2px 6px;font-size:11px}.pr-window[hidden]{display:none}
"""

PLANE_CSS += """
.topbar{display:flex;align-items:center;justify-content:flex-start;gap:30px;background:white;color:#203643;border-bottom:1px solid #dbe4e7;padding:10px max(16px,calc((100vw - 1460px)/2));min-height:65px}.topbar strong{font-size:21px;letter-spacing:-.03em}.topbar em{font-style:normal;color:#146f65}.topbar nav{display:flex;gap:18px;margin-right:auto}.topbar nav button{border:0;border-radius:0;padding:10px 3px;background:transparent;color:#627782;font-size:14px}.topbar nav button[aria-selected=true]{color:#146f65;box-shadow:inset 0 -2px #146f65;font-weight:600}main{padding-top:14px}.title-row h1{font-size:19px}.title-row{margin-bottom:12px}#review.hero-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(295px,35%);align-items:start;gap:14px}#review .scene-panel{grid-column:1;grid-row:1}#review .path-panel,#review .plane-panel{grid-column:2;grid-row:1;min-width:0}#review .panel[hidden],#final-paths[hidden],#flag-note[hidden]{display:none!important}#review .canvas-wrap{height:clamp(390px,61vh,720px);background:#eef3f7}#review .panel-heading{padding:10px 13px}#review .panel-body{padding:9px 12px}.report-key{display:flex;align-items:center;gap:7px;color:#465d67;font-size:12px;margin:2px}.report-key i{display:inline-block;width:10px;height:10px;border-radius:3px}#qc-stages,#final-paths{display:flex;flex-direction:column;gap:1px;padding:6px}#final-paths{overflow:auto;max-height:40vh}#qc-stages button,#final-paths button{text-align:left;border:1px solid transparent;border-radius:4px;padding:5px 8px;background:white}#qc-stages button[aria-pressed=true],#final-paths button[aria-pressed=true]{background:#e2efeb;color:#154d45;border-color:#a5c7bd}#qc-segments select,#plane-select{width:100%;max-width:100%}.plane-panel .phase-controls[hidden]{display:none}.plane-panel .pr-values div{background:#f4f8f7;padding:5px 8px;border-radius:5px;border:0}.plane-panel .pr-values{border:0;gap:4px}.scene-toolbar{flex-wrap:wrap}
@media(max-width:760px){.topbar{flex-wrap:wrap;gap:8px}.topbar nav{gap:8px}#review.hero-grid{display:flex;flex-direction:column}#review .panel{width:100%}#review .path-panel{order:0}#review .scene-panel{order:1}#review .plane-panel{order:2}#review .canvas-wrap{height:370px}#qc-stages{flex-direction:row;overflow:auto}#qc-stages button{white-space:nowrap}#final-paths{max-height:130px}}
@media print{.topbar nav{display:none}#review.hero-grid{display:block}#review .plane-panel[hidden]{display:block!important}#review .path-panel{display:none}}

"""