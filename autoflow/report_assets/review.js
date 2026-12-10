"use strict";
const $=id=>document.getElementById(id);
const two=n=>String(n).padStart(2,"0");
const escape=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const bytes=s=>{if(typeof Uint8Array.fromBase64==="function")return Uint8Array.fromBase64(s);const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<a.length;i++)a[i]=b.charCodeAt(i);return a;};
const fmt=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):"—";
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>{const len=Math.hypot(...a)||1;return a.map(v=>v/len)};
const camera=()=>({yaw:0,pitch:0,zoom:1,x:0,y:0});
const tabNames=["overview","processing","review"];
const layers=Object.fromEntries(Array.from(document.querySelectorAll("[data-layer]"),el=>[el.dataset.layer,el]));
const ink={graph:"#91caff",removed:"#ff7786",retained:"#ffcb76",mask:"#5f9fce",planes:"#ff8b9f"};
let data,stages,stageIndex=0,decisionIndex=0,decisionView="changes",current="overview",phase=0,planeIndex=0;
let stageCamera=camera(),sceneCamera=camera(),timer,picks=[],bounds,surface,planeSlices=new Map();
let selectedCenterline=null,selectedOmission=null;
function activePanel(name,focus=false){
 current=name;
 tabNames.forEach(tab=>{const b=$("tab-"+tab),active=tab===name;b.setAttribute("aria-selected",active);b.tabIndex=active?0:-1;$(tab).hidden=!active;});
 if(name!=="review")stop();
 if(name==="processing"){revealStage();drawStage();}
 if(name==="review"){planeDetails();drawScene();}
 if(focus)$("tab-"+name).focus();
}
tabNames.forEach((name,i)=>{
 const button=$("tab-"+name);
 button.onclick=()=>data&&activePanel(name);
 button.onkeydown=e=>{
  const next={ArrowLeft:(i+2)%3,ArrowRight:(i+1)%3,Home:0,End:2}[e.key];
  if(data&&next!==undefined){e.preventDefault();activePanel(tabNames[next],true);}
 };
});
if(window.parent!==window)document.addEventListener("keydown",event=>{
 if(event.defaultPrevented||event.isComposing||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey||
    event.target.isContentEditable||event.target.closest?.("input,select,textarea"))return;
 if(event.key==="ArrowUp"||event.key==="ArrowDown"){
  event.preventDefault();
  window.parent.postMessage({type:"autoflow-case-step",direction:event.key==="ArrowUp"?-1:1},"*");
 }else if(!event.repeat&&(event.key==="1"||event.key==="2")){
  event.preventDefault();
  window.parent.postMessage({type:"autoflow-case-decision",decision:event.key==="1"?"pass":"fail",href:location.href},"*");
 }
});
function issues(){
 const count=data.issues.length;
 $("issueCount").textContent=count+(count===1?" finding":" findings");
 $("issueList").innerHTML=data.issues.map((row,i)=>{
  const kind={error:"error",warning:"warning"}[row.kind]||"missing";
  const plane=data.planes.find(p=>p.index===row.link.plane);
  const link=plane?"Inspect "+plane.name:row.link.stage?"Inspect step":"Source evidence";
  return '<div class="issue"><span class="status '+kind+'">'+escape(row.status)+'</span><div><h3>'+escape(row.title)
   +'</h3><p class="muted">'+escape(row.action)+'</p><p class="evidence">'+escape(row.summary)
   +'</p></div><button class="action primary" data-issue="'+i+'">'+escape(link)+' →</button></div>';
 }).join("")||'<p class="pad">No actionable findings were recorded.</p>';
 $("issueList").querySelectorAll("button").forEach(button=>button.onclick=()=>{
  const {link}=data.issues[Number(button.dataset.issue)];
  if(link.plane!==undefined){
   selectedCenterline=null;
   planeIndex=data.planes.findIndex(p=>p.index===link.plane);
   phase=Math.min(data.phaseCount-1,Math.max(0,link.phase));setSlice(true);activePanel("review",true);return;
  }
  const j=stages.findIndex(s=>s[0]===link.stage);
  if(j<0){const evidence=$("source-evidence");evidence.open=true;evidence.scrollIntoView({block:"start"});return;}
  if(link.record){
   const item=data.decisions[link.stage].find(r=>r.code===link.record);
   selectStage(j,stageRecords(j,"changes").indexOf(item));
  }else selectStage(j);
  activePanel("processing",true);
 });
}
function revealStage(){
 const list=$("stageList"),item=list.querySelector('[aria-pressed="true"]');
 if(!item)return;
 const top=item.offsetTop,bottom=top+item.offsetHeight;
 if(top<list.scrollTop)list.scrollTop=top;
 if(bottom>list.scrollTop+list.clientHeight)list.scrollTop=bottom-list.clientHeight+4;
}
function stageRecords(i=stageIndex,view=decisionView){
 const name=stages[i][0];
 if(view==="changes")return data.decisions[name]||[];
 return (data.pathAudit[name]||[]).filter(r=>r.action===view);
}
function installPathAudit(audit){
 data.pathAudit={};
 const groups=new Map(data.groups.map(g=>[g.key,g]));
 for(const [name,records] of Object.entries(audit||{})){
  const changes=data.decisions[name]||=[];
  const changed=new Map(changes.map(r=>[r.group+"\n"+r.id,r]));
  const paths=[];
  for(const record of records){
   const prior=changed.get(record.group+"\n"+record.id);
   if(record.action==="removed"&&prior){
    Object.assign(prior,record);
    continue;
   }
   const group=groups.get(record.group);
   if(record.action==="removed")continue;
   const code=(group?.prefix||"P")+"-"+(record.action==="retained"?"R":"H")+String(paths.length+1).padStart(3,"0");
   paths.push({...record,code,groupName:group?.name||record.group});
  }
  data.pathAudit[name]=paths;
 }
 const signature=points=>JSON.stringify(points);
 const retained=new Map();
 for(const row of data.pathAudit["Flow-C filtering"]||[]){
  if(row.action!=="retained"||!row.points?.length)continue;
  retained.set(row.group+"\n"+signature(row.points),row.code);
  retained.set(row.group+"\n"+signature(row.points.slice().reverse()),row.code);
 }
 data.pathNames=new Map((data.extractedPaths||[]).map(path=>[
  path.id,retained.get(path.group+"\n"+signature(path.points))
 ]).filter(([,name])=>name));
}
const pathName=index=>data.pathNames.get(index)||"Path "+index;
function key(color,label){return '<span class="key" style="--swatch:'+color+'">'+escape(label)+'</span>';}
function selectStage(i,j=0,view="changes"){
 stageIndex=i;
 const [name]=stages[i], mode=$("decisionMode");
 const choices=["changes","retained","resegmented"];
 const available=choices.filter(choice=>stageRecords(i,choice).length>0);
 decisionView=available.includes(view)?view:available[0]||"changes";
 decisionIndex=Math.max(0,Math.min(j,stageRecords().length-1));
 for(const option of mode.options)option.disabled=!available.includes(option.value);
 mode.hidden=available.length<2;
 mode.value=decisionView;
 const records=stageRecords();
 $("stageTitle").textContent=name;
 $("corrTools").hidden=name!=="Segment & BGC"||!loaded.prep.pcmra.count;
 $("stageFooter").hidden=name==="Segment & BGC";
 $("stageLegend").hidden=name==="Segment & BGC";
 $("pathPickTip").hidden=!data.order.includes(name)||!available.length;
 const placement=name==="Plane Placement";
 $("showChanges").parentElement.hidden=placement||name==="Mask cleanup";
 document.querySelectorAll(".stage").forEach((button,k)=>button.setAttribute("aria-pressed",k===i));
 if(placement){
  showMissingPlanes();
  if(current==="processing"){revealStage();drawStage();}
  return;
 }
 $("focusChange").textContent="Focus segment";
 $("changeTitle").textContent=records.length?"Decisions":"Stage result";
 $("changeCount").textContent=records.length?records.length+" records":"";
 $("changes").innerHTML=records.map((r,k)=>'<button class="change" aria-label="'+escape(r.action+" "+r.code)+'" aria-pressed="'+(k===decisionIndex)+'"><span>'+escape(r.code||r.group)+'</span><em>'+escape(r.action.charAt(0).toUpperCase()+r.action.slice(1))+'</em></button>').join("");
 $("changes").querySelectorAll("button").forEach((button,k)=>button.onclick=()=>selectStage(i,k,decisionView));
 const list=$("changes"),selected=list.querySelector('[aria-pressed="true"]');
 if(selected){
  const top=selected.offsetTop-list.offsetTop;
  if(top<list.scrollTop||top+selected.offsetHeight>list.scrollTop+list.clientHeight)list.scrollTop=Math.max(0,top-35);
 }
 const r=records[decisionIndex],detail=$("changeDetail");
 detail.hidden=false;
 $("focusChange").hidden=!r?.points.length;
 detail.innerHTML=r?'<strong>'+escape(r.action.charAt(0).toUpperCase()+r.action.slice(1))+'</strong><br>'+escape(r.reason)
  +"<br>"+escape(r.groupName||r.group)+(r.nodes?.length?"<br>"+r.nodes.map(escape).join(" → "):"")+auditFacts(r,name)
  :escape(stageSummary(name));
 detail.style.borderTop=r?"":"0";detail.style.marginTop=r?"":"0";detail.style.paddingTop=r?"":"0";
 const graphSteps=data.order.includes(name);
 const addDecisionLegend=(records.some(r=>r.action!=="retained")?key(ink.removed,decisionView==="resegmented"?"Resegmented":"Changed input"):"")+(records.some(r=>r.action==="retained")?key(ink.retained,"Retained"):"");
 $("stageLegend").innerHTML=graphSteps?data.groups.map(g=>key(g.color,g.name)).join("")+addDecisionLegend
 :name==="Skeleton"?key(ink.mask,"Segmentation mask")+data.groups.map(g=>key(g.color,g.name)).join("")
 :key(ink.mask,"Segmentation mask")+(i>2?key(ink.graph,"Final centerline"):"");
 $("showChanges").disabled=!records.length;
 $("showChanges").parentElement.lastChild.textContent=decisionView==="changes"?" Highlight changes":" Highlight selected path";
 if(current==="processing"){revealStage();drawStage();}
}
function auditFacts(r,name){
 const facts=[];
 const flow=name==="Flow-C filtering"&&Object.hasOwn(r,"score");
 if(r.pointCount!==undefined)facts.push(["Points",r.pointCount],["Edges",r.edgeCount]);
 if(flow){
  facts.push(["Flow-C",fmt(r.score,6)],["Cutoff",fmt(r.threshold,6)]);
  if(Number.isFinite(r.signedConfidence))facts.push(["Signed-score magnitude",fmt(r.signedConfidence,6)]);
 }
 if(Number.isFinite(r.areaFraction))facts.push(["In-mask area",fmt(100*r.areaFraction,1)+"%"],["Required area",fmt(100*r.areaThreshold,1)+"%"]);
 if(r.labels?.length)facts.push(["Source labels",r.labels.join(", ")]);
 if(r.evaluatedPass!==undefined&&r.evaluatedPass!==null)facts.push(["Evaluated pass",r.evaluatedPass]);
 if(r.decisionPass!==undefined&&r.decisionPass!==null)facts.push([r.action==="resegmented"?"Resegmented pass":"Deletion pass",r.decisionPass]);
 if(r.auditId)facts.push(["Audit ID",r.auditId]);
 return facts.length?'<dl class="volumes facts">'+facts.map(([label,value])=>"<dt>"+escape(label)+"</dt><dd>"+escape(value)+"</dd>").join("")+"</dl>":"";
}
function nearestPath(rows,project,x,y){
 let best=null;
 for(const row of rows){
  let last=null;
  for(const point of row.points){
   const p=project(point),a=last||p;
   const dx=p[0]-a[0],dy=p[1]-a[1],length=dx*dx+dy*dy;
   const t=length?Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/length)):0;
   const distance=Math.hypot(x-a[0]-t*dx,y-a[1]-t*dy),depth=a[2]+t*(p[2]-a[2]);
   if(distance<=8&&(!best||distance<best.distance-.25||Math.abs(distance-best.distance)<=.25&&depth>best.depth)){
    best={row,distance,depth};
   }
   last=p;
  }
 }
 return best?.row;
}
function pickStagePath(x,y,after){
 const name=stages[stageIndex][0];
 if(!data.order.includes(name))return;
 const canvas=$(after?"after":"before"),project=projector(canvas.clientWidth,canvas.clientHeight,stageCamera);
 const views=after?["retained"]:decisionView==="resegmented"?["resegmented"]:["changes","retained"];
 const paths=views.flatMap(view=>stageRecords(stageIndex,view).map(({points},index)=>({points,index,view})));
 const match=nearestPath(paths,project,x,y);
 if(match)selectStage(stageIndex,match.index,match.view);
}
const groupColor=key=>data.groups.find(g=>g.key===key)?.color||ink.graph;
const graphAt=(g,name,before=false)=>{
 const idx=data.order.indexOf(name);
 if(idx<0)return null;
 const candidates=data.order.slice(0,idx+1-Number(before));
 const key=candidates.findLast(k=>Object.hasOwn(g.stages,k));
 const row=g.geometry[g.stages[key]];
 if(!row)return null;
 return row.decoded||=( {points:new Float32Array(bytes(row.points).buffer),edges:new Uint32Array(bytes(row.edges).buffer),color:g.color} );
};
function combined(name,before){
 return data.groups.map(g=>graphAt(g,name,before)).filter(Boolean);
}
function groupedSkeleton(){
 const grouped=data.groups.flatMap(g=>{
  const graph=graphAt(g,"Voxel graph");
  if(!graph)return [];
  const {points:p}=graph;
  return [{color:g.color,points:Array.from({length:p.length/3},(_,i)=>p.subarray(i*3,i*3+3))}];
 });
 return grouped.length?grouped:[{color:ink.graph,points:data.skeleton}];
}
function stageSummary(name){
 if(name==="Segment & BGC"){
  const pcmra=loaded.prep.pcmra, report=data.correction;
  const correction=report.corr_algorithm||report.dual_venc_high?.corr_algorithm||"";
  const comparison=pcmra.before&&pcmra.after?"Both views share an intensity window.":"Only recorded, comparable encodings are shown.";
  return (data.segmentation?"Segmentation source: "+data.segmentation+". ":"")
   +(correction?"Correction: "+correction.replaceAll("_"," ")+". ":"")+comparison;
 }
 if(name==="Mask cleanup")return "Input mask temporal union and the prepared analysis mask.";
 if(name==="Skeleton")return data.skeleton.length+" recorded skeleton points.";
 if(name==="Path extraction")return (data.extractedPaths||[]).length+" extracted paths shown before smoothing.";
 if(name==="Final centerlines")return data.paths.length+" final paths across "+data.groups.length+" vessel groups.";
 const n=combined(name,false).length;
 if(data.missing[name]?.length)return "Decision evidence unavailable for "+data.missing[name].join(", ")+".";
 return n?"No change decisions recorded at this step. All available groups are shown.":"Stage output was unavailable.";
}
function maskSurface(row,labelId){
 if(!row)return null;
 if(!row.decoded){
  const p=new Float32Array(bytes(row.points).buffer),t=new Uint32Array(bytes(row.triangles).buffer);
  row.decoded=[
   Array.from({length:p.length/3},(_,i)=>p.subarray(i*3,i*3+3)),
   Array.from({length:t.length/3},(_,i)=>t.subarray(i*3,i*3+3)),
   row.labels?new Int32Array(bytes(row.labels).buffer):[],
   row.key?new Map(row.key.map(item=>[item.id,item.color])):null,
   row.samples||[]
  ];
 }
 if(labelId===undefined)return row.decoded;
 const [points,triangles,ids,colors,samples]=row.decoded;
 if(!colors?.has(labelId))return null;
 row.selected||=new Map();
 if(!row.selected.has(labelId)){
  const faces=triangles.filter((_,i)=>ids[i]===labelId);
  row.selected.set(labelId,[points,faces,new Int32Array(faces.length).fill(labelId),colors,
   samples.filter(group=>group.id===labelId)]);
 }
 return row.selected.get(labelId);
}
function maskLegend(input,prepared){
 const labels=new Map();
 for(const item of [...(input?.key||[]),...(prepared?.key||[])])labels.set(item.id,item);
 $("stageLegend").innerHTML=labels.size?[...labels.values()].map(row=>key(row.color,row.name)).join(""):key(ink.mask,"Segmentation mask");
}
function drawStage(){
 if(current!=="processing")return;
 const name=stages[stageIndex][0],isGraph=data.order.includes(name);
 if(name==="Segment & BGC"){
  const pcmra=loaded.prep.pcmra,index=Number($("corrPhase").value);
  if(pcmra.count)requestCorr(index);
  const frame=pcmra.frames[index];
  $("beforeCount").textContent=pcmra.before?"Uncorrected PC-MRA":"Unavailable";
  $("afterCount").textContent=pcmra.after?pcmra.afterTitle:"Unavailable";
  for(const [i,k] of ["before","after"].entries()){
   const available=i?pcmra.after:pcmra.before;
   if(frame?.[i])paintCorr($(k),i);
   else paint($(k),stageCamera,{empty:!available||loadErrors.has("corrFrame"+index)?"PC-MRA unavailable":"Loading PC-MRA…"});
  }
  return;
 }
 const selected=stageRecords()[decisionIndex];
 const rows=$("showChanges").checked?(decisionView==="changes"?stageRecords():selected?[selected]:[]):[];
 for(const [i,k] of ["before","after"].entries()){
  const after=i===1,o={},side=$(after?"afterCount":"beforeCount");
  if(isGraph){
   o.graphs=combined(name,!after);
   if(!after&&name==="Voxel graph")o.skeleton=groupedSkeleton();
   o.records=after&&decisionView==="resegmented"?[]:rows;o.activeRecord=selected;o.after=after;
   side.textContent=o.skeleton?"Skeleton":o.graphs.reduce((n,g)=>n+g.edges.length/2,0).toLocaleString()+" edges";
  }else if(name==="Mask cleanup"||name==="Skeleton"&&!after){
   o.mask=true;
   const input=name==="Mask cleanup"&&!after;
   if(loaded.prep.masks){
    o.maskSurface=maskSurface(loaded.prep.masks[input?0:1]);
    if(!o.maskSurface&&(input||!surface[1].length&&!data.boundary.length))o.empty="Segmentation unavailable";
   }else if(loaded.prep.hasMasks){
    requestMasks();o.empty=loadErrors.has("maskFrames")?"Segmentation unavailable":"Loading segmentation…";
   }else if(input||!surface[1].length&&!data.boundary.length)o.empty="Segmentation unavailable";
   const names=loaded.prep.masks?.[input?0:1]?.key;
   side.textContent=input?(names?"Input labels · temporal union":"Input mask · temporal union"):(names?"Prepared labels":"Prepared mask");
  }else if(name==="Skeleton"){
   o.skeleton=groupedSkeleton();side.textContent="Skeleton";
  }else if(name==="Path extraction"){
   if(after)o.rawPaths=data.extractedPaths||[];else o.graphs=combined(data.order.at(-1),false);
   side.textContent=after?"Extracted paths":"Final graph";
  }else if(name==="Final centerlines"){
   if(after)o.center=true;else o.rawPaths=data.extractedPaths||[];
   side.textContent=after?"Smoothed and label-restored paths":"Extracted paths";
  }else{
   o.center=true;o.mask=true;o.planes=after;
   side.textContent=after?data.planes.length+" placed planes":"Centerlines";
   if(selectedOmission){
    const {labelId,maskCounts}=selectedOmission,audit=placementAudit(selectedOmission);
    o.placementAudit=audit;
    o.planes=false;
    o.dimCenter=true;
    const filtered=maskCounts?.input_union_voxels>0&&maskCounts.retained_group_voxels===0;
    if(filtered&&!after){
     if(loaded.prep.hasMasks&&!loaded.prep.masks)requestMasks();
     const target=maskSurface(loaded.prep.masks?.[0],labelId);
     if(target){o.maskSurface=target;o.center=false;}
     else if(loaded.prep.hasMasks&&!loaded.prep.masks&&!loadErrors.has("maskFrames"))o.empty="Loading input labels…";
     else o.empty="Input label surface unavailable";
    }
    side.textContent=filtered?(after?"Target removed by cleanup":"Input target label"):
     after?(audit.attempts.length?"Rejected plane positions":"Selected vessel · placement failed"):
      audit.branches.length?audit.branches.length+" candidate intervals":"Centerlines · no located candidate";
   }
  }
  paint($(k),stageCamera,o);
 }
 if(name==="Mask cleanup")maskLegend(...(loaded.prep.masks||[]));
 else if(name==="Skeleton")maskLegend(null,loaded.prep.masks?.[1]);
}
function initCorr(){
 $("corrPhase").innerHTML=Array.from({length:data.phaseCount},(_,i)=>'<option value="'+i+'">'+two(i)+'</option>').join("");
 $("corrAxis").onchange=()=>{updateSlicePosition(true);drawStage();};
 $("corrMode").onchange=()=>{updateSlicePosition();drawStage();};
 $("corrPhase").onchange=drawStage;
 $("corrSlice").oninput=()=>{updateSlicePosition();scheduleStage();};
 updateSlicePosition(true);
}
function updateSlicePosition(reset=false){
 const a=loaded.prep.pcmra;
 if(!a.count)return;
 const axis=Number($("corrAxis").value),slider=$("corrSlice"),mip=$("corrMode").value==="mip";
 slider.max=a.shape[axis]-1;if(reset)slider.value=Math.floor(a.shape[axis]/2);
 $("slicePosition").hidden=mip;
 const slice=Number(slider.value)*(a.strides?.[axis]??1)+1;
 const total=(a.nativeShape||a.shape)[axis];
 $("corrPosition").textContent=slice+" / "+total;
}
function paintCorr(canvas,side){
 const a=loaded.prep.pcmra,axis=Number($("corrAxis").value),slice=Number($("corrSlice").value),frame=Number($("corrPhase").value);
 const mip=$("corrMode").value==="mip",w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return;
 hideQuick(canvas);
 const d=Math.min(devicePixelRatio,2),width=Math.round(w*d),height=Math.round(h*d);
 if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
 const ctx=canvas.getContext("2d");ctx.setTransform(d,0,0,d,0,0);ctx.fillStyle="#0d1b2a";ctx.fillRect(0,0,w,h);
 const data=a.frames[frame][side];
 const shape=a.shape,stride=[shape[1]*shape[2],shape[2],1],hor=[1,0,0][axis],vert=[2,2,1][axis];
 const nx=shape[hor],ny=shape[vert];
 const tileKey=side+"-"+frame+"-"+axis;
 a.tiles||={};
 let tile=mip?a.tiles[tileKey]:null;
 if(!tile){tile=document.createElement("canvas");tile.width=nx;tile.height=ny;
 const tc=tile.getContext("2d"),img=tc.createImageData(nx,ny);
 for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
  const base=x*stride[hor]+(ny-1-y)*stride[vert];let v=0;
  if(mip){for(let z=0;z<shape[axis];z++)v=Math.max(v,data[base+z*stride[axis]]);}
  else v=data[base+slice*stride[axis]];
  const o=4*(x+y*nx);img.data[o]=img.data[o+1]=img.data[o+2]=v;img.data[o+3]=255;
 }
 tc.putImageData(img,0,0);if(mip)a.tiles[tileKey]=tile;}
 const scale=Math.min((w-22)/(nx*a.resolution[hor]),(h-20)/(ny*a.resolution[vert]));
 const sw=nx*a.resolution[hor]*scale,sh=ny*a.resolution[vert]*scale;
 ctx.drawImage(tile,(w-sw)/2,(h-sh)/2,sw,sh);
}

function projectPlane(p){
 const n=unit(p.normal),u=unit(cross(n,Math.abs(n[2])>.9?[0,1,0]:[0,0,1])),v=unit(cross(n,u));
 const areas=(p.series?.[data.metrics.findIndex(row=>row[0]==="Area")]||[]).filter(a=>Number.isFinite(a)&&a>0).sort((a,b)=>a-b);
 const half=1.5*(areas.length?Math.min(7.5,Math.max(2.3,1.15*Math.sqrt(areas[Math.floor(areas.length/2)]/Math.PI))):4);
 return [[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>p.p.map((x,i)=>x+half*(a*u[i]+b*v[i])));
}
const sectionGeometry=new WeakMap();
function measuredSection(plane,frame){
 const slice=plane.slices[frame];
 if(!slice?.m)return null;
 if(sectionGeometry.has(slice))return sectionGeometry.get(slice);
 const normal=unit(plane.normal),axisIndex=normal.reduce((best,value,i)=>Math.abs(value)<Math.abs(normal[best])?i:best,0);
 const axis=[0,0,0];axis[axisIndex]=1;
 const u=unit(cross(axis,normal)),v=cross(normal,u),mask=bytes(slice.m),size=slice.size;
 const at=(x,y)=>{
  if(x<0||x>=size||y<0||y>=size)return false;
  const i=y*size+x;
  return Boolean((mask[i>>2]>>(2*(i%4)))&3);
 };
 const point=(x,y)=>plane.p.map((p,i)=>p+slice.fov*((x/size-.5)*u[i]-(y/size-.5)*v[i]));
 const fill=[],border=[];
 for(let y=0;y<size;y++){
  for(let x=0;x<size;){
   if(!at(x,y)){x++;continue;}
   const start=x;
   while(at(x,y)){
    if(!at(x,y-1))border.push([point(x,y),point(x+1,y)]);
    if(!at(x,y+1))border.push([point(x,y+1),point(x+1,y+1)]);
    if(x===start)border.push([point(x,y),point(x,y+1)]);
    if(!at(x+1,y))border.push([point(x+1,y),point(x+1,y+1)]);
    x++;
   }
   fill.push([point(start,y),point(x,y),point(x,y+1),point(start,y+1)]);
  }
 }
 const geometry=fill.length?{fill,border}:null;
 sectionGeometry.set(slice,geometry);
 return geometry;
}
const maskColors=["#73a6d2","#80b7d7","#759ec8","#96bedb","#6e9ec8","#979ecf"];
const viewScale=(w,h,c)=>Math.min(w/(bounds.extent*.91),h/(bounds.extent*1.10))*c.zoom;
function projector(w,h,c){
 const ca=Math.cos(c.yaw),sa=Math.sin(c.yaw),cb=Math.cos(c.pitch),sb=Math.sin(c.pitch);
 const scale=viewScale(w,h,c);
 return p=>{
  // The posterior view starts with patient right on screen right and superior up.
  const x=p[0]-bounds.mid[0],y=p[2]-bounds.mid[2],z=p[1]-bounds.mid[1];
  const u=x*ca+z*sa,t=z*ca-x*sa,v=y*cb-t*sb,d=t*cb+y*sb, perspective=bounds.distance/(bounds.distance-d);
  return [w/2+c.x+u*scale*perspective,h/2+c.y-v*scale*perspective,d];
 };
}
function paint(canvas,c,mode){
 const w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return [];
 const dpi=Math.min(devicePixelRatio,1.75);
 if(canvas.width!==Math.round(w*dpi)||canvas.height!==Math.round(h*dpi)){canvas.width=Math.round(w*dpi);canvas.height=Math.round(h*dpi);}
 const ctx=canvas.getContext("2d"),project=projector(w,h,c);
 ctx.setTransform(dpi,0,0,dpi,0,0);
 const gpu=drawQuick(canvas,c,mode,w,h,dpi);
 if(gpu)ctx.clearRect(0,0,w,h);
 else{
 const bg=ctx.createRadialGradient(w*.5,h*.44,0,w*.5,h*.44,Math.max(w,h)*.68);
 bg.addColorStop(0,"#233b53");bg.addColorStop(1,"#0d1b2a");ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
 ctx.fillStyle="#6385a04a";for(let x=12;x<w;x+=21)for(let y=12;y<h;y+=21)ctx.fillRect(x,y,1,1);
 }
 function path(pts){ctx.beginPath();pts.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));}
 function stroke(pts,color,width=1.4,dash=[]){if(pts.length<2)return;path(pts);ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
 function fill(pts,color){path(pts);ctx.closePath();ctx.fillStyle=color;ctx.fill();}
 function point(p,r,color){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();}
 if(mode.empty){
  ctx.font="13px system-ui";ctx.fillStyle="#c1d3e4";ctx.textAlign="center";ctx.fillText(mode.empty,w/2,h/2);return [];
 }
 ctx.textAlign="start";ctx.lineJoin="round";ctx.lineCap="round";
 if(mode.mask&&!gpu){
  const [vertices,triangles,labels,colors]=mode.maskSurface||surface, verts=vertices.map(project);
  const faces=triangles.map(([a,b,d],i)=>[a,b,d,verts[a][2]+verts[b][2]+verts[d][2],labels[i]]);
  faces.sort((a,b)=>a[3]-b[3]);
  for(const [a,b,d,,label] of faces){
   const ps=[verts[a],verts[b],verts[d]],v=ps[1],u=ps[0],q=ps[2];
   const face=(v[0]-u[0])*(q[1]-u[1])-(v[1]-u[1])*(q[0]-u[0]);
   const color=colors?.get(label)||maskColors[(label||0)%maskColors.length];
   fill(ps,color+(colors?(face>0?"ec":"bc"):(face>0?"38":"21")));
  }
 }
 if(mode.mask&&!mode.maskSurface&&!surface[1].length){
  ctx.fillStyle="#73a6d288";
  for(const p of data.boundary){const [x,y]=project(p);ctx.fillRect(x,y,1.5,1.5);}
 }
 for(const group of mode.maskSurface?.[4]||[]){
  const color=mode.maskSurface[3].get(group.id);
  for(const p of group.points)point(project(p),1.2,color);
 }
 if(mode.skeleton)for(const g of mode.skeleton){ctx.fillStyle=g.color;for(const p of g.points){const [x,y]=project(p);ctx.fillRect(x-.75,y-.75,1.5,1.5);}}
 for(const g of mode.graphs||(mode.graph?[mode.graph]:[])){
  const packed=g.points, pts=Array.from({length:packed.length/3},(_,i)=>project(packed.subarray(i*3,i*3+3)));
  ctx.beginPath();for(let i=0;i<g.edges.length;i+=2){const a=pts[g.edges[i]],b=pts[g.edges[i+1]];if(a&&b){ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);}}
  ctx.strokeStyle=g.color||ink.graph;ctx.lineWidth=1.15;ctx.stroke();
 }
 if(mode.center){
  const selectedPath=mode.pick?(selectedCenterline??data.planes[planeIndex]?.pathId):null;
  ctx.globalAlpha=mode.dimCenter ? .26 : Number.isInteger(selectedPath)&&selectedPath>=0 ? .82 : 1;
  data.paths.forEach(p=>{if(p.id!==selectedPath)stroke(p.points.map(project),groupColor(p.group),2);});
  ctx.globalAlpha=1;
  data.paths.filter(p=>p.id===selectedPath).forEach(p=>stroke(p.points.map(project),"#ffd46a",3.1));
 }
 if(mode.rawPaths)mode.rawPaths.forEach(p=>stroke(p.points.map(project),groupColor(p.group),1.65));
 if(!gpu)nativeLayers(ctx,project,mode);
 if(mode.placementAudit)drawPlacementEvidence(ctx,project,mode.placementAudit,stroke,fill,point);
 if(mode.records)mode.records.forEach(r=>{
  if(!r.points.length)return;
  const pts=r.points.map(project), active=r===mode.activeRecord,kept=r.action==="retained",color=kept?ink.retained:ink.removed;
  if(pts.length>1)stroke(pts,color,active?3.7:2.2,mode.after&&!kept?[4,4]:[]);
  else point(pts[0],active?5:3,color);
  if(active){const [x,y]=pts[Math.floor(pts.length/2)];ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.strokeStyle=color;ctx.lineWidth=1;ctx.stroke();
   ctx.font="bold 11px system-ui";ctx.fillStyle=color;
   if(c.zoom>=2&&r.nodeAnchors?.length)r.nodeAnchors.forEach(([label,p],i)=>{const [px,py]=project(p);point([px,py],2.7,color);ctx.fillText(label,px-27,py+(i?18:-11));});
   else ctx.fillText(r.code||"",x+10,y-6); }
 });
 const result=[];
 if(mode.planes)data.planes.forEach((p,i)=>{
  if(!p.quad)return;
  const active=mode.pick&&selectedCenterline===null&&i===planeIndex;
  result.push({i,mid:project(p.p),active,corners:p.quad.map(project)});
 });
 // The projection's depth increases toward the camera. Draw far planes first.
 result.sort((a,b)=>a.mid[2]-b.mid[2]);
 const far=result[0]?.mid[2]??0,near=result.at(-1)?.mid[2]??0;
 for(const item of result){
  const {corners,active,mid}=item, depth=(mid[2]-far)/Math.max(1,near-far);
  const color=active?"#ffdb7f":'rgba(255, 130, 153, '+(.83+.16*depth)+')';
  const section=active?measuredSection(data.planes[item.i],phase):null;
  if(section){
   stroke(corners.concat([corners[0]]),"#ffdb7f66",1.1,[3,3]);
   ctx.beginPath();
   for(const polygon of section.fill){
    const [first,...rest]=polygon.map(project);
    ctx.moveTo(first[0],first[1]);
    for(const p of rest)ctx.lineTo(p[0],p[1]);
    ctx.closePath();
   }
   ctx.fillStyle="#ffce62ab";ctx.fill();
   ctx.beginPath();
   for(const [a,b] of section.border){
    const x=project(a),y=project(b);
    ctx.moveTo(x[0],x[1]);ctx.lineTo(y[0],y[1]);
   }
   ctx.strokeStyle="#fff1bb";ctx.lineWidth=1.5;ctx.stroke();
  }else{
   if(mode.pick&&!active)fill(corners,'rgba(255, 99, 139, '+(.14+.08*depth)+')');
   stroke(corners.concat([corners[0]]),color,active?2:1.6+.25*depth);
  }
  if(active)point(mid,2.8,color);
  item.color=color;
 }
 for(const item of result.filter(item=>item.active)){
  const {corners,i,active,color}=item,[right,centerY]=corners.reduce((a,p)=>p[0]>a[0]?p:a),x=Math.min(w-28,right+3),y=centerY-8;
  ctx.fillStyle=active?"#ffdb7f":"#274760";ctx.fillRect(x,y,24,16);ctx.fillStyle=active?"#1b2d3e":"#e9f8ff";
  ctx.font="bold 10px system-ui";ctx.fillText(two(data.planes[i].index),x+6,y+11);
  item.box=[x,y];item.color=color;
 }
 const origin=[w-37,h-34], m=bounds.mid, center=project(m);
 const step=bounds.extent*.025, markerScale=18/(step*viewScale(w,h,c));
 const directions=[
  [[0,0,1],"H","#9fe9a8"],[[0,1,0],"P","#9accff"],
  [[-1,0,0],"L","#ffb2bd"],[[1,0,0],"R","#ffb2bd"]
 ];
 ctx.font="bold 11px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";
 for(const [axis,label,color] of directions){
  const end=project(axis.map((value,i)=>m[i]+step*value));
  const dx=(end[0]-center[0])*markerScale,dy=(end[1]-center[1])*markerScale;
  const length=Math.hypot(dx,dy);
  if(length<5)continue;
  stroke([origin,[origin[0]+dx,origin[1]+dy]],color,1.4);
  ctx.fillStyle=color;
  ctx.fillText(label,origin[0]+dx+7*dx/length,origin[1]+dy+7*dy/length);
 }
 ctx.textAlign="start";ctx.textBaseline="alphabetic";
 return result;
}

function bindView(id,getCamera,draw,onPick){
 const canvas=$(id),schedule=oncePerPaint(draw);let start,last,dragged;
 canvas.onpointerdown=e=>{if(e.button!==0&&e.button!==1)return;start=last=[e.clientX,e.clientY];dragged=false;canvas.setPointerCapture(e.pointerId);};
 canvas.onpointermove=e=>{
  if(!last)return;
  if(Math.hypot(e.clientX-start[0],e.clientY-start[1])>3)dragged=true;
  if(dragged){
   const c=getCamera(),dx=e.clientX-last[0],dy=e.clientY-last[1];
   if(e.shiftKey||e.buttons===4){c.x+=dx;c.y+=dy;}else{c.yaw+=dx*.012;c.pitch+=dy*.012;}schedule();
  }
  last=[e.clientX,e.clientY];
 };
 canvas.onpointerup=e=>{if(!dragged&&last&&onPick){const rect=canvas.getBoundingClientRect();onPick(e.clientX-rect.left,e.clientY-rect.top);}last=null;};
 canvas.onpointercancel=()=>{last=null};
 canvas.addEventListener("wheel",e=>{e.preventDefault();const c=getCamera();c.zoom=Math.max(.42,Math.min(4,c.zoom*Math.exp(-e.deltaY*.0015)));schedule();},{passive:false});
 canvas.onkeydown=e=>{const d={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]}[e.key];if(!d)return;e.preventDefault();const c=getCamera();c.yaw+=d[0];c.pitch+=d[1];draw();};
}
function pickScene(x,y){
 const number=picks.find(({box})=>box&&x>=box[0]&&x<=box[0]+24&&y>=box[1]&&y<=box[1]+16);
 if(number){choosePlane(number.i);return;}
 if(layers.center.checked){
  const canvas=$("scene"),project=projector(canvas.clientWidth,canvas.clientHeight,sceneCamera);
  const hit=nearestPath(data.paths,project,x,y);
  if(hit){chooseCenterline(hit.id);return;}
 }
 const inQuad=corners=>{
  const signs=corners.map(([a,b],i)=>{const [cx,cy]=corners[(i+1)%4];return (cx-a)*(y-b)-(cy-b)*(x-a);});
  return signs.every(v=>v>=0)||signs.every(v=>v<=0);
 };
 const plane=picks.findLast(({corners})=>inQuad(corners));
 if(plane)choosePlane(plane.i);
}
function choosePlane(i){selectedCenterline=null;planeIndex=i;setSlice(true);planeDetails();drawScene();}
function chooseCenterline(id){
 const segments=data.paths.filter(path=>path.id===id);
 if(!segments.length)return;
 selectedCenterline=id;
 layers.center.checked=true;
 const group=data.groups.find(item=>item.key===segments[0].group);
 $("pathGroup").textContent=group?.name||"";
 $("pathGroup").hidden=!group;
 const length=segments.reduce((total,row)=>total+row.points.reduce((arc,p,i)=>{
  const before=row.points[i-1];
  return before?arc+Math.hypot(p[0]-before[0],p[1]-before[1],p[2]-before[2]):arc;
 },0),0);
 $("pathLength").textContent=fmt(length)+" mm";
 const linked=data.planes.filter(plane=>plane.pathId===id);
 const list=$("pathPlanes");
 list.replaceChildren();
 for(const plane of linked){
  const button=document.createElement("button");
  button.type="button";
  button.className="action";
  button.textContent=plane.name;
  button.onclick=()=>choosePlane(data.planes.indexOf(plane));
  list.append(button);
 }
 $("pathPlanesEmpty").hidden=linked.length>0;
 planeDetails();
 drawScene();
}
function focusPlane(){
 const canvas=$("scene"),path=data.paths.find(row=>row.id===selectedCenterline);
 const anchor=path?path.points[Math.floor(path.points.length/2)]:data.planes[planeIndex]?.p;
 if(!anchor)return;
 const w=canvas.clientWidth,h=canvas.clientHeight;
 Object.assign(sceneCamera,{zoom:2.35,x:0,y:0});
 const [x,y]=projector(w,h,sceneCamera)(anchor);
 sceneCamera.x=w/2-x;sceneCamera.y=h/2-y;
 drawScene();
}
function setSlice(show){$("sliceGroup").hidden=!show;$("toggleSlice").textContent=show?"Hide 2D":"Show 2D";$("toggleSlice").setAttribute("aria-expanded",show);}
function setPhase(p){phase=p;scheduleReview();}
function stop(){clearInterval(timer);timer=undefined;$("play").textContent="Play";$("play").setAttribute("aria-label","Play cardiac cycle");}
function drawSlice(){
 if($("sliceGroup").hidden)return;
 const p=data.planes[planeIndex],canvas=$("slice"),ctx=canvas.getContext("2d"),r=p?.slices[phase],w=260;
 if(canvas.width!==w||canvas.height!==w){canvas.width=canvas.height=w;}
 ctx.clearRect(0,0,w,w);
 ctx.imageSmoothingEnabled=true;
 if(!r){ctx.fillStyle="#dbe6ed";ctx.font="12px system-ui";ctx.fillText("Slice unavailable",18,24);$("sliceUnit").textContent="";return;}
 const key=p.index+"-"+phase;
 if(!planeSlices.has(key)){
  const gray=r.g?bytes(r.g):new Uint8Array(r.graySize*r.graySize),mask=bytes(r.m),size=r.size;
  const val=(x,y)=>{if(x<0||x>=size||y<0||y>=size)return 0;const idx=y*size+x;return (mask[idx>>2]>>(2*(idx%4)))&3;};
  const image=document.createElement("canvas"),pixels=document.createElement("canvas");
  const g=r.graySize;image.width=image.height=g;pixels.width=pixels.height=size;
  const imageCtx=image.getContext("2d"),im=imageCtx.createImageData(g,g);
  for(let i=0;i<gray.length;i++){const v=r.windowed?gray[i]:Math.max(0,Math.min(255,(gray[i]-24)*1.16));im.data.set([v,v,v,255],i*4);}
  imageCtx.putImageData(im,0,0);
  const maskCtx=pixels.getContext("2d"),drop=maskCtx.createImageData(size,size),edge=new Path2D();
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
   const v=val(x,y);if(!v)continue;
   if(v===2)drop.data.set([255,167,51,148],4*(y*size+x));
   for(const [dx,dy,ax,ay,bx,by] of [[0,-1,0,0,1,0],[1,0,1,0,1,1],[0,1,1,1,0,1],[-1,0,0,1,0,0]]){
    if(!val(x+dx,y+dy)){edge.moveTo(x+ax,y+ay);edge.lineTo(x+bx,y+by);}
   }
  }
  maskCtx.putImageData(drop,0,0);
  if(planeSlices.size>=64)planeSlices.delete(planeSlices.keys().next().value);
  planeSlices.set(key,{image,pixels,edge});
 }
 const {image,pixels,edge}=planeSlices.get(key),source=$("imageMode").value==="image";
 $("imageMode").options[0].textContent=r.source;
 ctx.fillStyle="#14202d";ctx.fillRect(0,0,w,w);
 if(source)ctx.drawImage(image,0,0,w,w);
 if($("excluded").checked){ctx.imageSmoothingEnabled=false;ctx.drawImage(pixels,0,0,w,w);}
 if($("contour").checked){ctx.save();const z=w/r.size;ctx.scale(z,z);ctx.strokeStyle="#77ffb6";ctx.lineWidth=.72;ctx.stroke(edge);ctx.restore();}
 const mm=r.fov<25?5:10;
 ctx.fillStyle="#111c28aa";ctx.fillRect(9,w-39,Math.max(44,w*mm/r.fov+10),27);ctx.fillStyle="#fff";ctx.fillRect(14,w-19,w*mm/r.fov,2);ctx.font="11px system-ui";ctx.fillText(mm+" mm",14,w-25);
 $("sliceUnit").textContent=(source?r.source:"Support only")+($("excluded").checked?" · Amber = excluded":"");
}
const waveX=(i,n)=>32+174*i/Math.max(1,n-1);
const ruleNames={
 shortest_ba_route:"Shortest BA route to the PCA entry",lowest_fh_endpoint:"Most inferior label endpoint",
 highest_fh:"Most superior flow inlet",lowest_z:"Most inferior flow endpoint",
 hf_longest:"Greatest FH span, then arc length",unique:"Unique eligible path",all:"Each distinct eligible entry",
 continuous_pca_inlet:"Proximal PCA from inlet",ba_pca_medial_entry:"Most medial PCA inlet",ba_pca_shortest_entry:"First BA–PCA entry",ba_pca_path_boundary:"BA and PCA on one path",
 ba_pca_shared_node:"PCA path entered at a shared BA node",flow_inlet_branch:"Flow inlet",
 flow_outlet_branch:"Flow outlet",label_reference_branch:"Reference vessel connection",
 portal_common_trunk:"Common PV route",portal_inlet:"Connection to PV",mpa_connected_trunk:"MPA at PA split",
 continuous_mca_exit:"Proximal MCA from ICA",mca_ica_exit:"ICA connection or MCA exit from a mixed junction",label_branch:"Label interval"};
const ruleText=value=>ruleNames[value]||String(value||"").replaceAll("_"," ");
function planeRule(placement){
 const box=$("placementRule"), trace=placement?.rule_trace;
 box.hidden=!trace;
 if(!trace)return;
 const choose=trace.path_selection,start=trace.start,position=trace.position,rows=[];
 const pathTitle=pathName(choose.path_index)+" · label interval "+choose.label_interval_index;
 rows.push(["Path selection",pathTitle+" · "+ruleText(choose.policy)]);
 if(Number.isFinite(choose.selection_distance_mm))rows.push(["Route to entry",
  fmt(choose.selection_distance_mm,2)+" mm from the inferior BA endpoint"+
  (choose.reference_path_indices.length?" · Paths "+choose.reference_path_indices.join(", "):"")]);
 const anchor=ruleText(start.connection||start.effective_anchor);
 const anchorPoint=start.point_mm.map(n=>fmt(n,2)).join(", ");
 rows.push(["Starting point",start.direction+" · "+anchor+(start.reference_labels.length?" · "+start.reference_labels.join(", "):"")
  +" · Path "+start.path_index+" at "+fmt(start.path_arc_mm,2)+" mm · LR/AP/FH ("+anchorPoint+") mm"]);
 if(start.condition)rows.push(["Case condition",start.condition.required.map((label,i)=>label+" "+(start.condition.available[i]?"present":"absent")).join(" · ")
  +(start.condition.applied?" · connection rule":" · inlet rule")]);
 if(start.fallback_reason)rows.push(["Fallback",ruleText(start.fallback_reason)]);
 const length=fmt(position.interval_length_mm,2)+" mm";
 let distance=fmt(position.distance_mm,2)+" mm";
 if(Number.isFinite(position.fraction))distance=fmt(100*position.fraction,1)+"% of "+length+" = "+distance;
 else if(position.midpoint_for_short_interval)distance+=" (midpoint of "+length+"; requested "+fmt(position.requested_offset_mm,2)+" mm)";
 else distance+=" into "+length;
 rows.push(["Position",distance+" · Path arc "+fmt(position.plane_path_arc_mm,2)+" mm"]);
 $("placementFields").innerHTML=rows.map(([title,value])=>"<dt>"+escape(title)+"</dt><dd>"+escape(value)+"</dd>").join("");
}
function ruleOutcomes(){
 const rules=data.planeRules||[],section=$("ruleOutcomes");
 section.hidden=!rules.length;
 $("ruleRows").innerHTML=rules.map(row=>{
  const reasons=Object.entries(row.excluded||{}).map(([reason,count])=>ruleText(reason)+" ("+count+")").join(" · ")||ruleText(row.reason);
  return "<details><summary>"+escape(row.label+" · "+row.placed+"/"+row.requested+" placed"+(reasons?" · "+reasons:""))+
   "</summary><pre>"+escape(JSON.stringify({condition:row.condition,placements:row.placements,omitted:row.omitted,
    excludedByVesselGroup:row.groupExcludedCandidates?.length?row.groupExcludedCandidates:undefined},null,2))+"</pre></details>";
 }).join("");
}

const placementReasons={
 removed_by_group_component_filter:"Removed by the vessel-group connected-component filter",
 removed_by_majority_vote:"Removed by temporal majority voting",
 no_label_path:"No centerline through this vessel label",
 no_label_path_in_vessel_group:"No centerline through this label in its vessel group",
 no_supported_pca_route:"No PCA route supports the requested section",
 ambiguous_pca_local_outlet:"Adjacent PCA outlets tie after ranking toward the head",
 no_branch_support:"The section has no support from the selected vessel branch",
 no_label_section:"The section has no measurable area for this vessel label",
 ambiguous_label_branch:"Multiple branches matched the placement rule",
 ambiguous_ba_pca_entry:"More than one PCA entry tied under the BA connection rule",
 ambiguous_mpa_daughter_connection:"The main pulmonary trunk could not be uniquely connected to its daughter arteries",
 portal_inlet_not_found:"The target vein inlet at the portal connection could not be found",
 fov_boundary_contact:"The section reached the FOV contact threshold used by this report",
 ba_pca_entry_unreachable:"No connected route from the BA to the PCA entry",
 label_reference_not_found:"The reference vessel connection could not be found",
 flow_inlet_branch_not_found:"No inlet branch matched the placement rule",
 flow_direction_unavailable:"Flow direction could not be determined",
 center_outside_label:"The proposed center lies outside this vessel label",
 ambiguous_portal_confluence:"More than one portal confluence matched the rule",
 duplicate_landmark_position:"The rule selected a position already used by another plane"
};
const placementReason=code=>placementReasons[code]||ruleText(code);
function omittedPosition(row,item){
 const trace=item.rule_trace||item.placement?.rule_trace;
 const position=trace?.position;
 const spec=row.placements?.find(placement=>placement.placement_index===item.placement_index)?.spec;
 const anchor=ruleText(trace?.start?.effective_anchor||item.anchor||spec?.anchor);
 const count=item.requested_plane_count;
 let target="";
 if(Number.isFinite(position?.fraction))target=fmt(100*position.fraction,1)+"% of vessel interval";
 else if(Number.isFinite(position?.distance_mm))target=fmt(position.distance_mm,2)+" mm into vessel interval";
 else if(spec?.fractions?.length)target=spec.fractions.map(n=>fmt(n*100,0)+"%").join(", ");
 else if(Number.isFinite(spec?.offset_mm))target=fmt(spec.offset_mm,1)+" mm · "+ruleText(spec.position);
 return [count>1?count+" positions":"",anchor,target].filter(Boolean).join(" · ");
}
const omissionAudit=new WeakMap();
const candidateColors=["#ffd56d","#65e9df","#ff8eb7","#b4a0ff","#83d48c","#8dbdff","#ffb379","#ecf184","#dd9ff7","#8adbee","#ecaa93","#a7cfff"];
const branchKey=row=>row.path_index+":"+(row.segment_index??0);
const point3=value=>Array.isArray(value)&&value.length===3&&value.every(Number.isFinite);
const closestSample=(points,target)=>points.reduce((best,point,i)=>{
 const distance=(point[0]-target[0])**2+(point[1]-target[1])**2+(point[2]-target[2])**2;
 return distance<best.distance?{i,distance}:best;
},{i:0,distance:Infinity}).i;

function archivedEndpoints(rows,hint){
 const endpoint=(row,end)=>{
  const node=end?row.end_node:row.start_node;
  return node>=0?row.group_name+":"+node:branchKey(row)+":"+Number(end);
 };
 const inbound=hint.endpoint==="flow_start";
 const oriented=rows.map(r=>{
  const known=Math.abs(r.flow_sign)===1;
  const ends=[endpoint(r,false),endpoint(r,true)];
  if(r.flow_sign===-1)ends.reverse();
  return {r,known,ends};
 });
 const side=inbound?0:1;
 const choices=oriented.filter(({r,known,ends})=>known&&!oriented.some(other=>
  other.r!==r&&(other.known?other.ends[1-side]===ends[side]:other.ends.includes(ends[side]))));
 if(choices.length!==hint.candidate_count)return [];
 return choices.map(({r})=>({...r,point_mm:((r.flow_sign===-1)===inbound)?r.end_point:r.start_point}));
}

function archivedAttempt(path,arc){
 if(!path||!Number.isFinite(arc)||arc<0)return null;
 let distance=0;
 for(let i=1;i<path.length;i++){
  const a=path[i-1],b=path[i],step=Math.hypot(...b.map((value,k)=>value-a[k]));
  if(step>0&&arc<=distance+step){
   return a.map((value,k)=>value+(b[k]-value)*(arc-distance)/step);
  }
  distance+=step;
 }
 return null;
}

function placementAudit(row){
 if(omissionAudit.has(row))return omissionAudit.get(row);
 const omitted=row.omitted||[],indices=new Set(omitted.map(item=>item.placement_index));
 const evaluations=(row.placements||[]).filter(item=>item.status==="omitted"||indices.has(item.placement_index));
 const audit=evaluations.flatMap(item=>[...item.branch_selection||[],...item.trunk_selection||[]]);
 const rows=row.candidates||[],topology=row.topologyCandidates?.length?row.topologyCandidates:rows;
 const paths=new Map(data.paths.map(path=>[path.id,path.points]));
 const join=(key)=>audit.flatMap(item=>Array.isArray(item[key])?item[key]:[]);
 let shortlist=[],scope="Recorded label intervals";
 const entries=join("ba_pca_entries");
 const referenced=join("reference_candidates");
 const trunk=join("pulmonary_trunk_candidates");
 const endpointAudit=audit.find(item=>item.connection_fallback==="flow_endpoint"&&Number.isInteger(item.candidate_count));
 const namedEndpoints=join("endpoint_candidates");
 const reconstructed=endpointAudit&&!namedEndpoints.length?archivedEndpoints(topology,endpointAudit):[];
 if(omitted.some(item=>item.reason==="ambiguous_ba_pca_entry")&&entries.length){
  const distances=entries.map(item=>item.ba_distance_mm).filter(Number.isFinite);
  const minimum=Math.min(...distances);
  shortlist=(distances.length===entries.length?entries.filter(item=>Math.abs(item.ba_distance_mm-minimum)<=1e-6):entries);
  scope="Competing BA entry routes";
 }else if(trunk.length){
  shortlist=trunk;
  scope="Recorded main pulmonary trunk candidates";
 }else if(referenced.length&&evaluations.some(item=>item.status==="omitted")){
  shortlist=referenced;
  scope="Recorded reference connections";
 }else if(namedEndpoints.length||reconstructed.length){
  shortlist=namedEndpoints.length?namedEndpoints:reconstructed;
  scope=namedEndpoints.length?"Eligible flow endpoints":"Flow endpoints reconstructed from archived topology";
 }else{
  const attempted=omitted.filter(item=>Number.isInteger(item.path_index));
  const selected=rows.filter(candidate=>attempted.some(item=>item.path_index===candidate.path_index&&
   (item.rule_trace?.path_selection?.label_interval_index??candidate.segment_index)===candidate.segment_index));
  shortlist=selected.length?selected:rows;
  if(selected.length)scope="Intervals used for rejected positions";
 }
 const groupExcluded=row.groupExcludedCandidates||[];
 const excludedKeys=new Set(groupExcluded.map(branchKey));
 if(groupExcluded.length)scope=shortlist.length?"Branch evidence":"Intervals excluded by vessel group";
 const controls=new Map();
 for(const item of [...shortlist,...groupExcluded]){
  if(!Number.isInteger(item.path_index))continue;
  const id=branchKey(item);
  const base=rows.find(candidate=>branchKey(candidate)===id)||topology.find(candidate=>branchKey(candidate)===id)||item;
  const path=paths.get(item.path_index);
  const endpoints=[base.start_point,base.end_point].filter(point3);
  let points=endpoints;
  if(path?.length&&endpoints.length===2){
   const [first,last]=endpoints.map(point=>closestSample(path,point)).sort((a,b)=>a-b);
   points=[endpoints[0],...path.slice(first+1,last),endpoints[1]];
  }else if(path?.length&&!endpoints.length){
   points=path;
  }
  const existing=controls.get(id)||{base,points,markers:[],notes:new Set()};
  const at=item.entry_mm||item.connection_mm||item.point_mm;
  if(point3(at)&&!existing.markers.some(p=>p.every((v,i)=>v===at[i])))existing.markers.push(at);
  if(Number.isFinite(item.ba_distance_mm))existing.notes.add("BA route "+fmt(item.ba_distance_mm,2)+" mm");
  if(item.kind||item.connection_kind)existing.notes.add(String(item.kind||item.connection_kind).replaceAll("_"," "));
  if(excludedKeys.has(id))existing.notes.add("Outside vessel group");
  if(item.daughter_labels?.length)existing.notes.add("Daughters "+item.daughter_labels.map(id=>data.labelNames?.[id]||"label "+id).join(", "));
  controls.set(id,existing);
 }
 const branches=[...controls.values()].map((candidate,i)=>({...candidate,number:i+1,color:candidateColors[i%candidateColors.length]}));
 const attempts=omitted.flatMap(item=>{
  const direct=item.center_mm||item.center;
  const path=paths.get(item.path_index);
  const approx=point3(direct)?null:archivedAttempt(path,item.rule_trace?.position?.plane_path_arc_mm);
  const p=point3(direct)?direct:approx;
  return point3(p)?[{p,normal:point3(item.normal)?item.normal:null,approximate:!!approx,item}]:[];
 });
 const anchors=omitted.map(item=>item.rule_trace?.start?.point_mm).filter(point3);
 const focus=[...branches.flatMap(branch=>[...branch.points,...branch.markers]),...attempts.map(item=>item.p),...anchors];
 const report={branches,attempts,anchors,scope,focus,endpointAudit,
  drivingAudit:audit.find(item=>Number.isInteger(item.portal_outlet_candidates))};
 omissionAudit.set(row,report);
 return report;
}

function drawPlacementEvidence(ctx,project,audit,stroke,fill,point){
 for(const branch of audit.branches){
  if(branch.points.length>1)stroke(branch.points.map(project),branch.color,3.0);
  for(const marker of branch.markers){const p=project(marker);point(p,4.9,"#112235");point(p,3.2,branch.color);}
  const representative=branch.points.length>1?branch.points[0].map((v,i)=>(v+branch.points.at(-1)[i])/2):
   branch.markers[0]||branch.points[0];
  if(representative){
   const [x,y]=project(representative);
   ctx.fillStyle="#14283b";ctx.fillRect(x+4,y-12,20,14);
   ctx.font="bold 10px system-ui";ctx.fillStyle=branch.color;ctx.fillText(String(branch.number),x+7,y-2);
  }
 }
 for(const anchor of audit.anchors){
  const [x,y]=project(anchor);
  stroke([[x,y-5],[x+5,y],[x,y+5],[x-5,y],[x,y-5]],"#ffe9a2",1.6);
 }
 for(const attempt of audit.attempts){
  if(attempt.normal){
   const corners=projectPlane(attempt).map(project);
   fill(corners,"#ff667a35");stroke(corners.concat([corners[0]]),"#ff8295",2,[4,3]);
  }
  const [x,y]=project(attempt.p);
  stroke([[x-5,y-5],[x+5,y+5]],"#ff8295",2.6);
  stroke([[x-5,y+5],[x+5,y-5]],"#ff8295",2.6);
 }
}

function showMissingPlanes(){
 const rules=data.planeRules||[],list=$("changes"),detail=$("changeDetail"),focus=$("focusChange");
 const missing=rules.filter(row=>row.requested>row.placed||row.cviMissing?.length||["error","incomplete"].includes(row.status));
 $("changeTitle").textContent="Missing planes";
 $("changeCount").textContent=missing.length?missing.length+(missing.length===1?" vessel":" vessels"):"";
 focus.hidden=true;focus.textContent="Focus evidence";
 selectedOmission=null;
 $("stageLegend").innerHTML=key(ink.graph,"Final centerline")+key(ink.planes,"Placed planes");
 detail.hidden=!!missing.length;
 detail.style.borderTop="0";detail.style.marginTop="0";detail.style.paddingTop="0";
 detail.textContent=rules.length?"All expected planes were placed.":"No plane rule audit available.";
 list.innerHTML=missing.map((row,i)=>{
  const omitted=row.requested-row.placed;
  return '<button type="button" class="change" aria-pressed="'+(i===0)+'"><span>'+escape(row.label)+
   '</span><em>'+(omitted>0?omitted+" missing":row.cviMissing?.length?"CVI gap":"Count unavailable")+'</em></button>';
 }).join("");
 function show(row){
  selectedOmission=row;
  const audit=placementAudit(row),counts=row.maskCounts||{};
  const known=row.requested>row.placed;
  const count=known?row.placed+" of "+row.requested+" placed":row.placed+" placed · Expected count unavailable";
  const configured=!known&&row.configured_per_path>0
   ?'<p>Rule specifies '+row.configured_per_path+' per eligible path.</p>':"";
  const omissions=(row.omitted||[]).filter(item=>item.reason);
  const reasons=new Set(omissions.map(item=>item.reason));
  const otherReasons=[...new Set([row.reason,...Object.keys(row.excluded||{}),...(row.failure_reasons||[])])]
   .filter(reason=>reason&&!reasons.has(reason));
  const entries=omissions.map(item=>{
   const support=Number.isFinite(item.supported_phase_count)&&Number.isFinite(item.phase_count)?
     "Support in "+item.supported_phase_count+"/"+item.phase_count+" phases.":"";
   const sampled=Number.isInteger(item.sampled_label)?
     "Center sampled "+(data.labelNames?.[item.sampled_label]||("label "+item.sampled_label))+".":"";
   const offset=[omittedPosition(row,item),support,sampled].filter(Boolean).join(" ");
   return [placementReason(item.reason),offset];
  });
  entries.push(...otherReasons.map(reason=>[placementReason(reason),""]));
  for(const gap of row.cviMissing||[])entries.push([gap.label,gap.reason]);
  if(!entries.length)entries.push(["No omission reason recorded",""]);
  const supportSummary=Number.isFinite(counts.voted_voxels)&&Number.isFinite(counts.retained_group_voxels)?
   "<p>Voted label "+counts.voted_voxels.toLocaleString()+" → retained "+counts.retained_group_voxels.toLocaleString()+" voxels.</p>":"";
  const hint=audit.endpointAudit&&Number.isInteger(audit.endpointAudit.candidate_count)?
   "<p>"+audit.endpointAudit.candidate_count+" eligible "+escape(audit.endpointAudit.endpoint.replaceAll("_"," "))+
    " candidates. "+escape(placementReason(audit.endpointAudit.fallback_reason))+".</p>":"";
  const portal=audit.drivingAudit?
   "<p>"+audit.drivingAudit.outlet_candidates_leading_to_pv+"/"+audit.drivingAudit.portal_outlet_candidates+
    " outlets confirmed to lead to PV.</p>":"";
  const candidateList=audit.branches.length?"<strong>"+escape(audit.scope)+"</strong><ol class=\"candidate-list\">"+
   audit.branches.map(branch=>{
    const {base,number}=branch;
    const fields=[Number.isFinite(base.length_mm)?fmt(base.length_mm,2)+" mm":"",
     Number.isInteger(base.segment_index)?"segment "+(base.segment_index+1):"",...branch.notes].filter(Boolean);
    return '<li>'+key(branch.color,number+" · "+pathName(base.path_index))+(fields.length?"<small>"+escape(fields.join(" · "))+"</small>":"")+'</li>';
   }).join("")+"</ol>":"";
  const attempts=audit.attempts.length?
    "<p>Crosses mark rejected positions."+
    (audit.attempts.some(item=>item.approximate)?" Archived centers are reconstructed from the saved centerline.":"")+"</p>":"";
  detail.innerHTML="<strong>"+escape(row.label)+" · "+escape(count)+"</strong>"+configured+
   "<ul>"+entries.map(([reason,position])=>"<li>"+escape(reason)+
    (position?"<br><small>"+escape(position)+"</small>":"")+"</li>").join("")+"</ul>"+
   supportSummary+hint+portal+candidateList+attempts;
  detail.hidden=false;
  detail.style.borderTop="";
  detail.style.marginTop="";
  detail.style.paddingTop="";
  focus.hidden=!audit.focus.length;
  $("stageLegend").innerHTML=key(ink.graph,"Final centerline")+
   (audit.branches.length?key(candidateColors[0],"Numbered candidates"):"")+
   (audit.attempts.length?key("#ff8295","Rejected position"):"")+
   (audit.anchors.length?key("#ffe9a2","Rule anchor"):"");
  drawStage();
 }
 [...list.querySelectorAll("button")].forEach((button,i)=>button.onclick=()=>{
  for(const sibling of list.querySelectorAll("button"))sibling.setAttribute("aria-pressed",sibling===button);
  show(missing[i]);
 });
 if(missing.length)show(missing[0]);
}
function planeDetails(){
 $("phaseNumber").textContent=two(phase)+" / "+two(data.phaseCount-1);$("phase").value=phase;
 const p=data.planes[planeIndex],showPath=selectedCenterline!==null;
 $("pathInspector").hidden=!showPath;
 $("planeInspector").hidden=showPath||!p;
 $("toggleSlice").hidden=showPath||!p;
 $("focusPlane").textContent=showPath?"Focus path":"Focus plane";
 $("focusPlane").disabled=!showPath&&!p?.p;
 $("centerlinePath").value=showPath?String(selectedCenterline):"";
 $("planeTitle").textContent=showPath?pathName(selectedCenterline):p?.name||"Measurement planes";
 document.querySelectorAll("#planeBrowser .pick").forEach((button,k)=>button.setAttribute("aria-pressed",!showPath&&k===planeIndex));
 if(showPath||!p)return;
 const metrics=data.metrics,values=p.series.map(s=>s[phase]),metric=Math.max(0,$("measure").selectedIndex);
 $("planeName").textContent=p.pathId>=0?pathName(p.pathId):"";
 $("planeCoordinates").textContent=p.p?"LR / AP / FH · "+p.p.map(n=>fmt(n,1)).join(" / ")+" mm":"";
 const sectionState=$("sectionState");
 sectionState.hidden=!p.p;
 sectionState.textContent=p.slices[phase]?.m?"Gold contour · measured lumen":"Measured contour unavailable at this phase";
 planeRule(p.placement);
 const flagged=data.issues.find(q=>q.link.plane===p.index&&q.link.phase===phase);
 const fov=p.placement?.fov_boundary;
 const fovNote=fov?.status==="warning"?"FOV boundary contact "+fmt(100*fov.contact_fraction)+"% at placement. Measurements use the visible ROI.":"";
 const counts=p.wssWallCounts||[];
 const isWss=metrics[metric]?.[1]==="Pa" && metrics[metric][0].includes("WSS");
 const support=isWss && counts.length ? (counts[phase]>0 ? counts[phase]+" valid wall samples" : "No valid wall samples")
  +" · "+p.series[metric].filter(Number.isFinite).length+"/"+counts.length+" phases available" : "";
 const recovery=p.recovery?"Supplemental plane: "+p.recovery.method+" ("+p.recovery.coverage.join("/")+" valid phases).":"";
 const note=[recovery,support,fovNote,flagged?.title||(p.validity.startsWith("Current")?"":p.validity)].filter(Boolean).join(" ");
 $("planeNote").hidden=!note;
 $("planeNote").textContent=note;
 const card=i=>'<div><span class="small">'+metrics[i][0]+'</span><strong>'+fmt(values[i])+'</strong><span class="small">'+metrics[i][1]+'</span></div>';
 $("readings").innerHTML=data.includeMetrics?card(0)+card(metric===0?1:metric):"";
 $("volumes").innerHTML=data.includeMetrics?"<dt>"+(p.signedCycleVolume?"Net / beat":"Cycle volume")
  +"</dt><dd>"+fmt(p.summary[0])+" mL</dd><dt>Forward / reverse</dt><dd>"+fmt(p.summary[1])+" / "+fmt(p.summary[2])+" mL</dd>":"";
 $("waveTitle").textContent="Waveform · "+metrics[metric][1];
 const q=p.series[metric], finite=q.filter(Number.isFinite),max=Math.max(.01,...finite),min=Math.min(0,...finite);
 const y=v=>74-62*(v-min)/(max-min),x=i=>waveX(i,q.length), line=q.map((v,i)=>Number.isFinite(v)?(i&&Number.isFinite(q[i-1])?"L":"M")+x(i)+","+y(v):"").join(" ");
 $("wave").innerHTML='<path d="M32 11V74H206 M32 '+y(0)+'H206" fill="none" stroke="#ced8e1"/><path d="M'+x(phase)+' 9V75" stroke="#80a7c6" stroke-dasharray="3 3"/><path d="'+line+'" fill="none" stroke="#1b69ab" stroke-width="2"/>'+(Number.isFinite(q[phase])?'<circle cx="'+x(phase)+'" cy="'+y(q[phase])+'" r="3.6" fill="#1b69ab"/>':'')+'<g fill="#576d81" font-size="9"><text x="2" y="14">'+fmt(max,max>=10?0:1)+'</text><text x="2" y="76">'+fmt(min,min<=-10?0:1)+'</text><text x="32" y="89">00</text><text x="194" y="89">'+two(data.phaseCount-1)+'</text></g>';
 drawSlice();
}
function init(){
 bounds={mid:data.bounds[0].map((x,i)=>(x+data.bounds[1][i])/2),extent:Math.max(1,...data.bounds[0].map((x,i)=>data.bounds[1][i]-x))};
 bounds.distance=Math.max(590,2.36*bounds.extent);
 surface=data.surface;
 data.planes.forEach(p=>{if(p.p&&p.normal)p.quad=projectPlane(p);});
 stages=[["Segment & BGC","Preprocessing"],["Mask cleanup","Preprocessing"],["Skeleton","Skeleton and graph"],
  ...data.order.map(name=>[name,"Skeleton and graph"]),["Path extraction","Centerlines and planes"],["Final centerlines","Centerlines and planes"],["Plane Placement","Centerlines and planes"]];

 let last;
 stages.forEach(([name,section],i)=>{
  if(last!==section){last=section;$("stageList").insertAdjacentHTML("beforeend",'<div class="stage-group">'+escape(section)+'</div>');}
  const button=document.createElement("button");button.className="stage";button.textContent=name;
  if(data.issues.some(f=>f.link.stage===name))button.insertAdjacentHTML("beforeend",'<span class="dot" aria-label="Flagged"></span>');
  button.onclick=()=>selectStage(i);$("stageList").append(button);
 });
 initCorr();
 const pathSelect=$("centerlinePath");
 const ids=[...new Set(data.paths.map(path=>path.id))];
 pathSelect.parentElement.hidden=!ids.length;
 for(const id of ids)pathSelect.add(new Option(pathName(id),String(id)));
 pathSelect.onchange=()=>{
  if(pathSelect.value!=="")chooseCenterline(Number(pathSelect.value));
  else{selectedCenterline=null;planeDetails();drawScene();}
 };
 data.planes.forEach((p,i)=>{const button=document.createElement("button");button.className="pick";button.innerHTML="<span>"+two(p.index)+"</span> "+escape(p.name);button.onclick=()=>choosePlane(i);$("planeBrowser").append(button);});
 for(const [input,key] of uiLayerPairs){
  if(loaded[key].available.length)continue;
  const status=data.status[key];
  disableLayer(input,status==="unsupported"?"Unsupported in this acquisition":status==="stale"?"Previous result · refresh after recalculation":"No current result recorded");
 }
 if(!data.spatial){
  for(const key of ["mask","center","planes"])disableLayer(key);
 }
 $("measure").innerHTML=data.metrics.map(row=>"<option>"+escape(row[0])+"</option>").join("");
 $("waveControls").hidden=!data.includeCurves;$("wave").hidden=!data.includeCurves;
 $("printReport").onclick=()=>window.print();
 const evidence=$("source-evidence");
 let evidenceWasOpen;
 window.addEventListener("beforeprint",()=>{evidenceWasOpen=evidence.open;evidence.open=true;});
 window.addEventListener("afterprint",()=>{evidence.open=evidenceWasOpen;});
 issues();ruleOutcomes();selectStage(0);planeDetails();
 bindView("before",()=>stageCamera,drawStage,(x,y)=>pickStagePath(x,y,false));
 bindView("after",()=>stageCamera,drawStage,(x,y)=>pickStagePath(x,y,true));
 bindView("scene",()=>sceneCamera,drawScene,pickScene);
 $("decisionMode").onchange=e=>selectStage(stageIndex,0,e.target.value);
 $("resetSteps").onclick=()=>{stageCamera=camera();if(stages[stageIndex][0]==="Segment & BGC"){$("corrAxis").value="2";$("corrMode").value="slice";$("corrPhase").value="0";updateSlicePosition(true);}drawStage();};$("resetScene").onclick=()=>{sceneCamera=camera();drawScene();};
 $("focusChange").onclick=()=>{
  const isPlacement=stages[stageIndex][0]==="Plane Placement";
  const points=isPlacement&&selectedOmission?placementAudit(selectedOmission).focus:stageRecords()[decisionIndex]?.points;
  if(!points?.length)return;
  const box=[0,1,2].map(axis=>points.reduce(([lo,hi],point)=>[Math.min(lo,point[axis]),Math.max(hi,point[axis])],[Infinity,-Infinity]));
  const extent=Math.max(...box.map(([lo,hi])=>hi-lo));
  const anchor=isPlacement?box.map(([lo,hi])=>(lo+hi)/2):points[Math.floor(points.length/2)];
  const canvas=$("before"),w=canvas.clientWidth,h=canvas.clientHeight;
  Object.assign(stageCamera,{zoom:isPlacement?Math.min(7,Math.max(1,bounds.extent*.65/Math.max(1,extent))):3.5,x:0,y:0});
  const [x,y]=projector(w,h,stageCamera)(anchor);stageCamera.x=w/2-x;stageCamera.y=h/2-y;
  $("showChanges").checked=true;drawStage();
 };
 $("showChanges").onchange=drawStage;Object.values(layers).forEach(input=>input.onchange=drawScene);
 $("focusPlane").onclick=focusPlane;
 $("focusPlane").disabled=!data.planes[0]?.p;
 $("phase").max=data.phaseCount-1;$("phase").oninput=e=>setPhase(Number(e.target.value));
 $("play").onclick=()=>{
  if(timer){stop();return;}
  const wrap=i=>i%data.phaseCount;
  readyPhase(wrap(phase+1));readyPhase(wrap(phase+2));
  let next=wrap(phase+1);
  timer=setInterval(()=>{
   if(phase!==wrap(next+data.phaseCount-1))next=wrap(phase+1);
   if(enabledKeys().some(k=>loaded[k].frames[next]===undefined&&!loadErrors.has(k+"Frame"+next))){readyPhase(next);return;}
   setPhase(next);next=wrap(next+1);readyPhase(next);readyPhase(wrap(next+1));
  },Math.max(80,(data.rr||1000)/data.phaseCount));
  $("play").textContent="Pause";$("play").setAttribute("aria-label","Pause cardiac cycle");
 };

 $("toggleSlice").onclick=()=>{setSlice($("sliceGroup").hidden);drawSlice();};
 ["contour","excluded","imageMode"].forEach(id=>$(id).onchange=drawSlice);$("measure").onchange=planeDetails;
 $("wave").onclick=e=>{
  const point=new DOMPoint(e.clientX,e.clientY).matrixTransform($("wave").getScreenCTM().inverse());
  setPhase(Math.min(data.phaseCount-1,Math.max(0,Math.round((point.x-32)/174*(data.phaseCount-1)))));
 };
 const resize=new ResizeObserver(()=>{if(current==="processing")scheduleStage();if(current==="review")scheduleScene();});
 ["before","after","scene"].forEach(id=>resize.observe($(id)));
 if(window.location.hash==="#review")activePanel("review");
}

function meshArrays(row){
 if(!row)return null;
 if(row.decoded)return row.decoded;
 return row.decoded={
  xyz:new Float32Array(bytes(row.points).buffer),cells:new Uint32Array(bytes(row.cells).buffer),
  values:row.value?new Float32Array(bytes(row.value).buffer):null,
  valid:row.valid?bytes(row.valid):null,
  heads:row.heads?new Uint32Array(bytes(row.heads).buffer):null
 };
}
function projected(data,project){
 return Array.from({length:data.length/3},(_,i)=>project(data.subarray(i*3,i*3+3)));
}
function colorBin(v,range,steps=255){
 if(!Number.isFinite(v))return -1;
 return Math.max(0,Math.min(steps,Math.round(steps*(v-range[0])/Math.max(range[1]-range[0],1e-8))));
}
const rgb=lut=>"rgb("+lut.join(",")+")";
function drawNativeWss(ctx,project,row,store){
 const a=meshArrays(row);if(!a)return;
 const pts=projected(a.xyz,project),faces=[];
 for(let o=0;o<a.cells.length;){
  const size=a.cells[o++],first=a.cells[o];
  for(let k=1;k<size-1;k++){
   const b=a.cells[o+k],c=a.cells[o+k+1],triangle=[first,b,c];
   if(a.valid&&triangle.some(i=>!a.valid[i]))continue;
   const s=(a.values[first]+a.values[b]+a.values[c])/3,col=colorBin(s,store.clim);
   if(col>=0)faces.push([pts[first],pts[b],pts[c],col,pts[first][2]+pts[b][2]+pts[c][2]]);
  }
  o+=size;
 }
 faces.sort((p,q)=>p[4]-q[4]);ctx.globalAlpha=store.config.render.opacity??1;
 const palette=store.lut.map(rgb);
 for(const [p,q,r,col] of faces){
  ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.lineTo(r[0],r[1]);ctx.closePath();
  ctx.fillStyle=palette[col];ctx.fill();
 }
 ctx.globalAlpha=1;
}
function drawNativeStreams(ctx,project,row,store){
 const a=meshArrays(row);if(!a)return;
 const pts=projected(a.xyz,project),palette=store.lut.map(rgb),buckets=new Array(256);
 for(let o=0;o<a.cells.length;){
  const size=a.cells[o++];
  for(let k=1;k<size;k++){
   const i=a.cells[o+k-1],j=a.cells[o+k];
   const c=a.values?colorBin((a.values[i]+a.values[j])/2,store.clim):128;
   if(c<0)continue;
   const p=pts[i],q=pts[j],lines=buckets[c]||=new Path2D();
   lines.moveTo(p[0],p[1]);lines.lineTo(q[0],q[1]);
  }
  o+=size;
 }
 ctx.lineWidth=store.config.render.line_width??1;ctx.globalAlpha=store.config.render.opacity??1;
 buckets.forEach((path,i)=>{ctx.strokeStyle=palette[i];ctx.stroke(path);});ctx.globalAlpha=1;
}
function drawNativePaths(ctx,project,rows,store){
 for(const [i,row] of rows){
  const a=meshArrays(row);if(!a)continue;
  const pts=projected(a.xyz,project);
  const color=store.info.find(p=>p.index===i)?.color||"#77e4ff";
  ctx.beginPath();
  for(let o=0;o<a.cells.length;){
   const size=a.cells[o++],p=pts[a.cells[o]];
   if(p)ctx.moveTo(p[0],p[1]);
   for(let k=1;k<size;k++){const q=pts[a.cells[o+k]];ctx.lineTo(q[0],q[1]);}
   o+=size;
  }
  ctx.strokeStyle=color;ctx.lineWidth=1;ctx.globalAlpha=.68;ctx.stroke();ctx.globalAlpha=1;
  if(a.heads){
   ctx.fillStyle=color;ctx.beginPath();
   for(let o=0;o<a.heads.length;){
    const n=a.heads[o++];
    for(let k=0;k<n;k++){const p=pts[a.heads[o+k]];ctx.moveTo(p[0]+1.6,p[1]);ctx.arc(p[0],p[1],1.6,0,Math.PI*2);}
    o+=n;
   }
   ctx.fill();
  }
 }
}
function nativeLayers(ctx,project,mode){
 for(const [show,key,draw] of [[mode.wss,"wss",drawNativeWss],[mode.stream,"stream",drawNativeStreams],[mode.path,"path",drawNativePaths]]){
  const store=loaded[key],frame=store.frames[phase];if(show&&frame)draw(ctx,project,frame,store);
 }
 const tke=loaded.tke.frames[phase];
 if(mode.tke&&tke){
  const a=meshArrays(tke),store=loaded.tke,palette=store.lut.map(rgb);
  for(let i=0;i<a.values.length;i++){
   const index=colorBin(a.values[i],store.clim);if(index<0)continue;
   const [x,y]=project(a.xyz.subarray(3*i,3*i+3));
   ctx.fillStyle=palette[index];ctx.fillRect(x-.75,y-.75,1.5,1.5);
  }
 }
}

const resourceMeta=JSON.parse($("resources").textContent);
const loaded=resourceMeta,pending=new Map(),loadErrors=new Map();
const layerLabels={wss:"WSS",stream:"Streamline velocity",path:"Pathlines",tke:"TKE"};
const units={wss:"Pa",stream:"m/s",tke:"J/m³"};
const uiLayerPairs=[["wss","wss"],["streams","stream"],["paths","path"],["tke","tke"]];
for(const [,key] of uiLayerPairs){
 loaded[key]||={available:[]};
 loaded[key].available||=[];
 loaded[key].frames=[];
}
loaded.prep||={pcmra:{count:0}};
loaded.prep.pcmra.frames=[];
function disableLayer(key,message){
 const input=layers[key];input.checked=false;input.disabled=true;
 if(!message)return;
 const note=document.createElement("small");note.className="layer-note";note.textContent=message;
 input.closest("label").after(note);
}
const enabledKeys=()=>uiLayerPairs.filter(([input])=>layers[input].checked).map(([,key])=>key);
function oncePerPaint(draw){
 let next=0;
 return ()=>{if(!next)next=requestAnimationFrame(()=>{next=0;draw();});};
}
const scheduleScene=oncePerPaint(()=>{if(current==="review")drawScene();});
const scheduleStage=oncePerPaint(()=>{if(current==="processing")drawStage();});
const scheduleReview=oncePerPaint(()=>{if(current==="review"){planeDetails();drawScene();}});
async function inflated(id){
 const tag=$(id);
 if(!tag)throw Error("Missing "+id);
 const stream=new Blob([bytes(tag.textContent.trim())]).stream().pipeThrough(new DecompressionStream("gzip"));
 const result=await new Response(stream).arrayBuffer();
 tag.remove();return result;
}
function resource(id,read,notify){
 if(loadErrors.has(id))return Promise.resolve(null);
 if(pending.has(id))return pending.get(id);
 const next=inflated(id).then(read).catch(err=>{loadErrors.set(id,err);return null;}).finally(()=>{
  pending.delete(id);if(notify)notify();
 });
 pending.set(id,next);return next;
}
function chunkReader(buffer){
 const n=new DataView(buffer).getUint32(0,true),meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,n)));
 const base=(4+n+3)&~3;
 return [meta,(range,T=Uint8Array)=>range?new T(buffer,base+range[0],range[1]/T.BYTES_PER_ELEMENT):null];
}
function linkedMesh(header,read){
 if(!header)return null;
 const {fields:f,n,count}=header;
 return {n,count,decoded:{xyz:read(f.xyz,Float32Array),cells:read(f.cells,Uint32Array),values:read(f.values,Float32Array),
  valid:read(f.valid),heads:read(f.heads,Uint32Array),rgba:read(f.rgba)}};
}
function requestFrame(key,index){
 const {frames,available}=loaded[key];
 if(!available.includes(index))return Promise.resolve(frames[index]=null);
 if(frames[index]!==undefined)return Promise.resolve(frames[index]);
 return resource(key+"Frame"+index,buffer=>{
  const [meta,read]=chunkReader(buffer);
  return frames[index]=key==="path"?meta.map(([i,m])=>[i,linkedMesh(m,read)]):linkedMesh(meta,read);
 },()=>{if(phase===index)scheduleScene();});
}
function readyPhase(index){return Promise.all(enabledKeys().map(key=>requestFrame(key,index)));}
function requestCorr(index){
 const a=loaded.prep.pcmra;
 if(a.frames[index])return Promise.resolve(a.frames[index]);
 return resource("corrFrame"+index,buffer=>{
  const [meta,read]=chunkReader(buffer),a0=read(meta[0]),a1=read(meta[1]);
  if(a.afterDelta)for(let i=0;i<a1.length;i++)a1[i]=a0[i]+((a1[i]>>>1)^-(a1[i]&1));
  return a.frames[index]=[a0,a1];
 },()=>{if(Number($("corrPhase").value)===index)scheduleStage();});
}
function requestMasks(){
 if(loaded.prep.masks)return Promise.resolve(loaded.prep.masks);
 return resource("maskFrames",buffer=>loaded.prep.masks=JSON.parse(new TextDecoder().decode(buffer)),scheduleStage);
}
let lastLegend="";
function legendFor(keys){
 const shown=keys.filter(key=>loaded[key]?.lut);
 const cache=shown.join(",");
 if(cache===lastLegend)return;
 lastLegend=cache;
 $("scale").hidden=!shown.length;
 $("scale").innerHTML=shown.map(key=>{
  const a=loaded[key],palette=a.lut, colors=[0,51,102,153,204,255].map(i=>"rgb("+palette[i].join(",")+")");
  return '<section>'+layerLabels[key]+' · '+units[key]+'<i style="background:linear-gradient(90deg,'+colors.join(",")+')"></i><div><span>'+fmt(a.clim[0],1)+'</span><span>'+fmt(a.clim[1],1)+'</span></div></section>';
 }).join("");
}
function drawScene(){
 if(current!=="review")return;
 const on=key=>layers[key].checked,selected=enabledKeys();
 for(const key of selected)requestFrame(key,phase);
 const loading=$("layerLoad"),waiting=selected.filter(k=>loaded[k].frames[phase]===undefined);
 const failed=waiting.filter(k=>loadErrors.has(k+"Frame"+phase));
 const absent=selected.filter(k=>!loaded[k].available.includes(phase)).map(k=>layerLabels[k]);
 const status=failed.length?"Layer unavailable":waiting.length?"Loading "+waiting.map(k=>layerLabels[k]).join(", ")+"…":
  absent.length?absent.join(", ")+" unavailable at this phase":"";
 if(loading.textContent!==status)loading.textContent=status;
 loading.hidden=!status;
 picks=paint($("scene"),sceneCamera,{mask:on("mask"),center:on("center"),planes:on("planes"),
  stream:on("streams"),
  path:on("paths"),wss:on("wss"),tke:on("tke"),pick:true,empty:data.spatial?"":"Spatial evidence unavailable"});
 legendFor(selected);
}

const quickGl=new WeakMap();
const shaderVS=[
 "attribute vec3 xyz; attribute vec4 rgba;",
 "uniform vec3 mid; uniform vec4 rotation; uniform vec4 view; uniform float pointSize; uniform float distance;",
 "varying vec4 color;",
 "void main(){",
 " vec3 p=xyz-mid;",
 " float ca=rotation.x,sa=rotation.y,cb=rotation.z,sb=rotation.w;",
 " float u=p.x*ca+p.y*sa, t=p.y*ca-p.x*sa;",
 " float v=p.z*cb-t*sb, d=t*cb+p.z*sb, q=1.0-d/distance;",
 " gl_Position=vec4(view.x*u+view.z*q,view.y*v+view.w*q,-d/distance,q);",
 " gl_PointSize=pointSize; color=rgba;",
 "}"
].join("\n");
const shaderFS=[
 "precision mediump float;",
 "uniform float opacity; uniform bool roundPoint; varying vec4 color;",
 "void main(){",
 " if(roundPoint&&length(gl_PointCoord-vec2(0.5))>0.5)discard;",
 " gl_FragColor=vec4(color.rgb,opacity*color.a);",
 "}"
].join("\n");
function shader(gl,kind,source){
 const sh=gl.createShader(kind);
 gl.shaderSource(sh,source);gl.compileShader(sh);
 if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
 return sh;
}
function webGlCanvas(front){
 if(quickGl.has(front))return quickGl.get(front);
 const image=document.createElement("canvas");
 let state=null;
 try{
  const gl=image.getContext("webgl",{alpha:true,depth:true,antialias:true,premultipliedAlpha:true});
  if(!gl||!gl.getExtension("OES_element_index_uint")){quickGl.set(front,null);return null;}
  const vs=shader(gl,gl.VERTEX_SHADER,shaderVS),fs=shader(gl,gl.FRAGMENT_SHADER,shaderFS);
  const prg=gl.createProgram();
  gl.attachShader(prg,vs);gl.attachShader(prg,fs);gl.linkProgram(prg);gl.deleteShader(vs);gl.deleteShader(fs);
  if(!gl.getProgramParameter(prg,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prg));
  gl.useProgram(prg);
  const attr=name=>gl.getAttribLocation(prg,name),uni=name=>gl.getUniformLocation(prg,name);
  state={image,gl,attrs:[attr("xyz"),attr("rgba")],u:Object.fromEntries(["mid","rotation","view","pointSize","roundPoint","opacity","distance"].map(k=>[k,uni(k)])),meshes:new WeakMap()};
  state.attrs.forEach(i=>gl.enableVertexAttribArray(i));
  gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0,0,0,0);
  image.className="qc-gpu";image.hidden=true;image.setAttribute("aria-hidden","true");
  front.before(image);front.classList.add("qc-foreground");
  image.addEventListener("webglcontextlost",()=>{image.remove();quickGl.set(front,null);if(front.id==="scene")scheduleScene();else scheduleStage();});
 }catch(error){
  // The 2D renderer also supports browsers without usable WebGL.
  image.remove();state=null;
 }
 quickGl.set(front,state);return state;
}
function glBuffer(gl,data,kind=gl.ARRAY_BUFFER){
 const buffer=gl.createBuffer();gl.bindBuffer(kind,buffer);gl.bufferData(kind,data,gl.STATIC_DRAW);return buffer;
}
function glMesh(state,source,create){
 let mesh=state.meshes.get(source);
 if(mesh)return mesh;
 const gl=state.gl,{positions,colors,indices,heads}=create();
 mesh={
  xyz:glBuffer(gl,positions),rgba:glBuffer(gl,colors),idx:glBuffer(gl,indices,gl.ELEMENT_ARRAY_BUFFER),
  len:indices.length,heads:heads?.length?glBuffer(gl,heads,gl.ELEMENT_ARRAY_BUFFER):null,nHeads:heads?.length||0
 };
 state.meshes.set(source,mesh);
 return mesh;
}
function glDraw(state,mesh,kind,opacity=1,heads=false){
 const {gl,attrs:[xyz,rgba],u}=state;
 const len=heads?mesh.nHeads:mesh.len;
 if(!len)return;
 gl.bindBuffer(gl.ARRAY_BUFFER,mesh.xyz);gl.vertexAttribPointer(xyz,3,gl.FLOAT,false,0,0);
 gl.bindBuffer(gl.ARRAY_BUFFER,mesh.rgba);gl.vertexAttribPointer(rgba,4,gl.UNSIGNED_BYTE,true,0,0);
 gl.uniform1i(u.roundPoint,Number(kind===gl.POINTS));gl.uniform1f(u.opacity,opacity);
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,heads?mesh.heads:mesh.idx);
 gl.drawElements(kind,len,gl.UNSIGNED_INT,0);
}
function colorBytes(text,fallback=[115,166,210]){
 if(typeof text!=="string"||!/^#[a-f0-9]{6}$/i.test(text))return fallback;
 return [1,3,5].map(i=>Number.parseInt(text.slice(i,i+2),16));
}
function glMaskGeometry(source){
 const [vertices,triangles,labels,paletteById]=source;
 const paletteForLabel=paletteById&&new Map([...paletteById].map(([id,color])=>[id,colorBytes(color)]));
 const n=triangles.length*3,positions=new Float32Array(n*3),colors=new Uint8Array(n*4),indices=new Uint32Array(n);
 const palette=maskColors.map(x=>colorBytes(x));
 let i=0;
 for(let j=0;j<triangles.length;j++){
  let col=paletteForLabel?.get(labels[j])||palette[(labels[j]||0)%palette.length];
  if(paletteForLabel){
   const [a,b,c]=Array.from(triangles[j],k=>vertices[k]);
   const normal=unit(cross(b.map((v,k)=>v-a[k]),c.map((v,k)=>v-a[k])));
   const shade=.68+.32*Math.abs(normal[0]*.36+normal[1]*.80+normal[2]*.48);
   col=col.map(value=>Math.round(value*shade));
  }
  for(const k of triangles[j]){
   positions.set(vertices[k],i*3);colors.set([...col,paletteForLabel?255:39],i*4);indices[i]=i++;
  }
 }
 return {positions,colors,indices};
}
function nativeIndices(cells,kind,valid){
 const room=new Uint32Array(cells.length*(kind==="triangles"?3:2));
 let n=0;
 for(let o=0;o<cells.length;){
  const count=cells[o++],first=cells[o];
  if(kind==="triangles"){
   for(let k=1;k<count-1;k++){
    const a=cells[o+k],b=cells[o+k+1];
    if(valid&&(!valid[first]||!valid[a]||!valid[b]))continue;
    room[n++]=first;room[n++]=a;room[n++]=b;
   }
  }else if(kind==="lines"){
   for(let k=1;k<count;k++){room[n++]=cells[o+k-1];room[n++]=cells[o+k];}
  }else{
   for(let k=0;k<count;k++)room[n++]=cells[o+k];
  }
  o+=count;
 }
 return room.subarray(0,n);
}
function glNativeGeometry(row,kind,{store,color}){
 const a=meshArrays(row),positions=a.xyz,colors=a.rgba?.length===positions.length/3*4?a.rgba:new Uint8Array(positions.length/3*4);
 if(store&&!store.palette)store.palette=store.lut.map(c=>[...c,255]);
 const solid=[...colorBytes(color),255],lut=store?.palette;
 for(let i=0;i<positions.length/3&&colors!==a.rgba;i++){
  const color=lut?(lut[colorBin(a.values?.[i],store.clim)]||lut[0]):solid;
  colors.set(color,4*i);
 }
 const indices=a.cells?nativeIndices(a.cells,kind,kind==="triangles"?a.valid:null):
  Uint32Array.from({length:positions.length/3},(_,i)=>i);
 return {positions,colors,indices,
  heads:a.heads?nativeIndices(a.heads,"points"):null};
}
function hideQuick(front){const known=quickGl.get(front);if(known)known.image.hidden=true;}
function drawQuick(front,c,mode,w,h,dpi){
 const needs=!mode.empty&&(mode.mask||mode.wss||mode.stream||mode.path||mode.tke);
 if(!needs){hideQuick(front);return false;}
 const state=webGlCanvas(front);
 if(!state)return false;
 const {gl,image,u}=state;
 image.hidden=false;
 if(image.width!==front.width||image.height!==front.height){image.width=front.width;image.height=front.height;}
 gl.viewport(0,0,image.width,image.height);
 gl.depthMask(true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.disable(gl.DEPTH_TEST);
 gl.uniform3fv(u.mid,bounds.mid);
 gl.uniform1f(u.distance,bounds.distance);
 gl.uniform4f(u.rotation,Math.cos(c.yaw),Math.sin(c.yaw),Math.cos(c.pitch),Math.sin(c.pitch));
 const scale=viewScale(w,h,c);
 gl.uniform4f(u.view,2*scale/w,2*scale/h,2*c.x/w,-2*c.y/h);
 gl.uniform1f(u.pointSize,3.2*dpi);
 if(mode.mask){
  const geometry=mode.maskSurface||surface;
  if(geometry[3]){gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);}
  glDraw(state,glMesh(state,geometry,()=>glMaskGeometry(geometry)),gl.TRIANGLES);
  gl.disable(gl.DEPTH_TEST);
 }
 const wss=loaded.wss.frames[phase],stream=loaded.stream.frames[phase],lines=loaded.path.frames[phase];
 if(mode.wss&&wss){
  gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
  glDraw(state,glMesh(state,wss,()=>glNativeGeometry(wss,"triangles",{store:loaded.wss})),gl.TRIANGLES,loaded.wss.config.render.opacity??1);
  gl.disable(gl.DEPTH_TEST);
 }
 if(mode.stream&&stream){
  gl.lineWidth(loaded.stream.config.render.line_width??1);
  glDraw(state,glMesh(state,stream,()=>glNativeGeometry(stream,"lines",{store:loaded.stream})),gl.LINES,loaded.stream.config.render.opacity??1);
 }
 if(mode.path&&lines){
  gl.lineWidth(1);
  for(const [i,row] of lines){
   if(!row)continue;
   const color=loaded.path.info.find(p=>p.index===i)?.color;
   const mesh=glMesh(state,row,()=>glNativeGeometry(row,"lines",{color}));
   glDraw(state,mesh,gl.LINES,row.decoded.rgba?1:.68);if(mesh.heads)glDraw(state,mesh,gl.POINTS,1,true);
  }
 }
 const tke=loaded.tke.frames[phase];
 if(mode.tke&&tke){
  gl.uniform1f(u.pointSize,2*dpi);
  const mesh=glMesh(state,tke,()=>glNativeGeometry(tke,"points",{store:loaded.tke}));
  glDraw(state,mesh,gl.POINTS,loaded.tke.config.render.opacity??1);
 }
 return true;
}

$("issueList").textContent="Loading case data…";$("issueList").classList.add("loading");
(async()=>{
 try{
  const stream=new Blob([bytes($("caseData").textContent.trim())]).stream().pipeThrough(new DecompressionStream("gzip"));
  data=await new Response(stream).json();
  const audit=$("processingAudit");
  let recorded={};
  if(audit){
   try{
    const auditStream=new Blob([bytes(audit.textContent.trim())]).stream().pipeThrough(new DecompressionStream("gzip"));
    recorded=await new Response(auditStream).json();
   }catch(error){console.warn("Path decision audit unavailable.",error);}
  }
  installPathAudit(recorded);
  $("issueList").classList.remove("loading");init();
  document.body.dataset.autoflowReportReady="true";
 }catch(error){$("issueList").textContent="Case data could not be opened in this browser.";console.error(error);}
})();
