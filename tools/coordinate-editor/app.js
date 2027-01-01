'use strict';
const $=id=>document.getElementById(id), clone=x=>JSON.parse(JSON.stringify(x));
let selection=new Set(),groupDrag=null,boxMode=false;
let points=[],saved=[],selected=0,revision='',token='',span=1,history=[],future=[],checks=[],plotReady=false,drag=null,planeBounds=null;
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
const point=id=>points.find(p=>p.light_index===id);
const dirty=()=>JSON.stringify(points)!==JSON.stringify(saved);
function notice(text){$('notice').textContent=text;}
function ranges(){return $('boundaries').value.split(',').filter(x=>x.trim()).map(v=>{const m=v.trim().match(/^(\d+):(\d+)$/);if(!m||+m[1]>+m[2])throw Error('Use boundary ranges such as 90:110,190:210');return [+m[1],+m[2]];});}
function checkAll(){
 let intervals;try{intervals=ranges();}catch(e){notice(e.message);return false;}
 const percent=Number($('tolerance').value);if(!Number.isFinite(percent)||percent<0){notice('Tolerance must be a nonnegative number.');return false;}
 const tolerance=percent/100*span;
 checks=points.map(p=>{const a=point(p.light_index-1),b=point(p.light_index+1),boundary=intervals.some(([lo,hi])=>p.light_index>=lo&&p.light_index<=hi);if(!a||!b)return {id:p.light_index,status:'endpoint',boundary};const mid={x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:(a.z+b.z)/2},radius=distance(a,b)/2,error=distance(p,mid);return {id:p.light_index,status:error>radius+tolerance?(boundary?'boundary':'fail'):'pass',boundary,error,radius,tolerance,excess:error-radius-tolerance};});return true;
}
function snapshot(){return {points:clone(points),selected,selection:[...selection]};}
function stash(){history.push(snapshot());if(history.length>100)history.shift();future=[];}
function restore(state){points=state.points;selected=state.selected;selection=new Set(state.selection||[selected]);}
function centroid(){const chosen=points.filter(p=>selection.has(p.light_index));return Object.fromEntries(['x','y','z'].map(a=>[a,chosen.reduce((n,p)=>n+p[a],0)/chosen.length]));}
function beginGroup(){groupDrag=snapshot();}
function translateGroup(delta){if(!groupDrag)return;for(const p of points){if(!selection.has(p.light_index))continue;const old=groupDrag.points.find(q=>q.light_index===p.light_index);for(const a of ['x','y','z'])p[a]=old[a]+(delta[a]||0);}refresh();}
function finishGroup(){if(!groupDrag)return;if(JSON.stringify(points)!==JSON.stringify(groupDrag.points)){history.push(groupDrag);if(history.length>100)history.shift();future=[];}groupDrag=null;refresh();}
function cancelGroup(){if(groupDrag)restore(groupDrag);groupDrag=null;drag=null;refresh();}
function color(id){const status=checks.find(c=>c.id===id)?.status;return status==='fail'?'#f87171':status==='boundary'?'#fbbf24':status==='endpoint'?'#c084fc':'#60a5fa';}
function select(id,additive=false){if(!point(id))return;if(additive){if(selection.has(id)&&selection.size>1){selection.delete(id);if(selected===id)selected=[...selection][0];}else{selection.add(id);selected=id;}}else{selected=id;selection=new Set([id]);}refresh();}
function updateInfo(){
 const p=point(selected),c=checks.find(c=>c.id===selected);if(!p)return;
 $('selectionInfo').textContent=`${selection.size} selected · active LED ${selected}. Handles move the whole selection; coordinate fields and repairs edit the active LED.`;
 $('led').value=selected;for(const axis of ['x','y','z'])$(axis).value=p[axis].toFixed(4);
 $('selectedStatus').textContent=c?.status==='fail'?'Fails neighbor check':c?.status==='boundary'?'Failure near a boundary':c?.status==='pass'?(c.boundary?'Pass · boundary region':'Pass'):'Endpoint: not checked';
 $('selectedStatus').style.color=color(selected);
 const a=point(selected-1),b=point(selected+1);$('average').disabled=!a||!b;
 $('averageInfo').textContent=a&&b?`Set LED ${selected} to the midpoint of LEDs ${selected-1} and ${selected+1}. Both neighbors stay fixed.`:'Averaging needs both numbered neighbors.';
 $('metrics').textContent=c?.error!==undefined?`Midpoint distance ${c.error.toFixed(2)} · allowed ${(c.radius+c.tolerance).toFixed(2)} · excess ${c.excess.toFixed(2)}. A midpoint repair passes this check by construction; it does not prove the physical position.`:'';
 $('previous').disabled=!point(selected-1);$('next').disabled=!point(selected+1);
 $('undo').disabled=!history.length;$('redo').disabled=!future.length;
 $('dirty').textContent=dirty()?'Unsaved changes':'Matches saved coordinates';
 const core=checks.filter(c=>c.status==='fail'),boundary=checks.filter(c=>c.status==='boundary');
 $('counts').textContent=`${core.length} failures · ${boundary.length} boundary warnings · ${points.length} lights`;
 $('failures').replaceChildren();for(const c of [...core,...boundary]){const b=document.createElement('button');b.textContent=c.id;b.className=c.status==='boundary'?'boundary':'';b.title=`Select LED ${c.id}`;b.onclick=()=>select(c.id);$('failures').append(b);}
}
function plot(){
 if(!window.editor3D||!points.length)return;
 window.editor3D.update(points,[...selection],points.map(p=>color(p.light_index)),{select,begin:beginGroup,move:translateGroup,end:finishGroup,cancel:cancelGroup},selected);plotReady=true;
}
window.addEventListener('editor3d-ready',plot);
function axes(){return $('plane').value.split('');}
function fitPlane(){const [a,b]=axes(),xs=points.map(p=>p[a]),ys=points.map(p=>p[b]);const pad=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys),1)*.07;planeBounds={a,b,minA:Math.min(...xs)-pad,maxA:Math.max(...xs)+pad,minB:Math.min(...ys)-pad,maxB:Math.max(...ys)+pad};}
function transform(){const rect=$('planeCanvas').getBoundingClientRect(),m=planeBounds,scale=Math.min((rect.width-60)/(m.maxA-m.minA),(rect.height-50)/(m.maxB-m.minB));return {width:rect.width,height:rect.height,scale,left:(rect.width-(m.maxA-m.minA)*scale)/2,bottom:(rect.height+(m.maxB-m.minB)*scale)/2};}
function pixel(p,t){return [t.left+(p[planeBounds.a]-planeBounds.minA)*t.scale,t.bottom-(p[planeBounds.b]-planeBounds.minB)*t.scale];}
function drawPlane(){
 if(!points.length||$('projectionView').hidden)return;if(!planeBounds)fitPlane();const canvas=$('planeCanvas'),t=transform(),dpr=window.devicePixelRatio||1;canvas.width=t.width*dpr;canvas.height=t.height*dpr;const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,t.width,t.height);
 ctx.strokeStyle='#34475f';ctx.lineWidth=1;ctx.beginPath();let prev;
 for(const p of points){const [x,y]=pixel(p,t);if(prev!==undefined&&p.light_index===prev+1)ctx.lineTo(x,y);else ctx.moveTo(x,y);prev=p.light_index;}ctx.stroke();
 for(const p of points){const [x,y]=pixel(p,t);ctx.beginPath();ctx.arc(x,y,selection.has(p.light_index)?7:3,0,Math.PI*2);ctx.fillStyle=selection.has(p.light_index)?'#fff':color(p.light_index);ctx.fill();if(Math.abs(p.light_index-selected)<=1){ctx.fillStyle='#e7edf5';ctx.font='13px system-ui';ctx.fillText(String(p.light_index),x+9,y-6);}}
 // Draw neighbors last so overlapping LEDs cannot obscure their outlines.
 for(const p of points.filter(p=>Math.abs(p.light_index-selected)===1)){
  const outline=p.light_index<selected?'#facc15':'#60a5fa';
  const [x,y]=pixel(p,t);ctx.beginPath();ctx.arc(x,y,11,0,Math.PI*2);
  ctx.strokeStyle='#0c111b';ctx.lineWidth=6;ctx.stroke();ctx.strokeStyle=outline;ctx.lineWidth=3;ctx.stroke();
  ctx.font='bold 13px system-ui';ctx.lineWidth=4;ctx.strokeStyle='#0c111b';ctx.strokeText(String(p.light_index),x+15,y-10);
  ctx.fillStyle=outline;ctx.fillText(String(p.light_index),x+15,y-10);
 }
 drawHandles(ctx,t);
 ctx.fillStyle='#aebed2';ctx.font='13px system-ui';ctx.fillText(`${planeBounds.a.toUpperCase()} horizontal / ${planeBounds.b.toUpperCase()} vertical`,12,20);
}
function refresh(renderPlot=true){if(!checkAll())return;updateInfo();drawPlane();if(renderPlot)plot();}
function moveSelected(xyz){if(Object.values(xyz).some(v=>!Number.isFinite(v))){notice('Coordinates must be finite numbers.');return;}stash();Object.assign(point(selected),xyz);refresh();}
$('apply').onclick=()=>{if(['x','y','z'].some(a=>$(a).value.trim()==='')){notice('Fill all three coordinates.');return;}moveSelected(Object.fromEntries(['x','y','z'].map(a=>[a,Number($(a).value)])));};
$('average').onclick=()=>{const a=point(selected-1),b=point(selected+1);if(a&&b){moveSelected({x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:(a.z+b.z)/2});notice(`LED ${selected} moved to the average of its neighbors. Review the shape before saving.`);}};
$('revertPoint').onclick=()=>{const p=saved.find(p=>p.light_index===selected);moveSelected({x:p.x,y:p.y,z:p.z});};
$('undo').onclick=()=>{if(!history.length)return;const state=history.pop();future.push({...snapshot(),refit:state.refit});restore(state);if(state.refit)refitViews();refresh();notice('Undid the last edit.');};
$('redo').onclick=()=>{if(!future.length)return;const state=future.pop();history.push({...snapshot(),refit:state.refit});restore(state);if(state.refit)refitViews();refresh();notice('Redid the edit.');};
$('single').onclick=()=>select(selected);
$('selectIds').onclick=()=>{try{const ids=new Set();for(const entry of $('selectionIds').value.split(',')){const m=entry.trim().match(/^(\d+)(?:[-:](\d+))?$/);if(!m)throw Error('Use LED numbers or ranges, such as 7,8,90-110.');const lo=+m[1],hi=+(m[2]??m[1]);if(hi<lo||hi-lo>points.length)throw Error('Invalid LED range.');for(let id=lo;id<=hi;id++){if(!point(id))throw Error(`LED ${id} does not exist.`);ids.add(id);}}selection=ids;selected=[...ids][0];refresh();}catch(e){notice(e.message);}};
$('previous').onclick=()=>select(selected-1);$('next').onclick=()=>select(selected+1);$('led').onchange=()=>{const id=Number($('led').value);if(point(id))select(id);else{notice('That LED index does not exist.');$('led').value=selected;}};
$('nextFailure').onclick=()=>{const ids=checks.filter(c=>c.status==='fail').map(c=>c.id);if(ids.length)select(ids.find(i=>i>selected)??ids[0]);else notice('No failures outside boundary regions.');};
$('plane').onchange=()=>{fitPlane();drawPlane();};$('fit').onclick=()=>{fitPlane();drawPlane();};$('tolerance').onchange=()=>refresh();$('boundaries').onchange=()=>refresh();
function drawHandles(ctx,t){
 if(!selection.size||boxMode)return;const [x,y]=pixel(centroid(),t),[a,b]=axes(),colors={x:'#ff7777',y:'#77dd88',z:'#77aaff'};
 function arrow(dx,dy,label){ctx.strokeStyle=colors[label];ctx.fillStyle=colors[label];ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dx,y+dy);ctx.stroke();ctx.beginPath();ctx.moveTo(x+dx,y+dy);if(dx){ctx.lineTo(x+dx-12,y-7);ctx.lineTo(x+dx-12,y+7);}else{ctx.lineTo(x-7,y+dy+12);ctx.lineTo(x+7,y+dy+12);}ctx.closePath();ctx.fill();ctx.font='bold 14px system-ui';ctx.fillText(label.toUpperCase(),x+dx+10,y+dy-8);}
 arrow(65,0,a);arrow(0,-65,b);ctx.fillStyle='#fff';ctx.fillRect(x-8,y-8,16,16);ctx.strokeStyle='#121b29';ctx.lineWidth=2;ctx.strokeRect(x-8,y-8,16,16);
}
const canvas=$('planeCanvas');canvas.addEventListener('pointerdown',e=>{
 if(!points.length||e.button!==0)return;const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,t=transform(),[cx,cy]=pixel(centroid(),t),[a,b]=axes();
 const additive=e.shiftKey||e.ctrlKey||e.metaKey;let mode=null;
 if(!additive){if(Math.abs(x-cx)<=11&&Math.abs(y-cy)<=11)mode='plane';else if(x>cx+11&&x<cx+75&&Math.abs(y-cy)<12)mode=a;else if(y<cy-11&&y>cy-75&&Math.abs(x-cx)<12)mode=b;}
 if(!mode){let best=null,dist=14;for(const p of points){const xy=pixel(p,t),d=Math.hypot(xy[0]-x,xy[1]-y);if(d<dist){best=p;dist=d;}}if(!best)return;if(additive){select(best.light_index,true);return;}if(!selection.has(best.light_index))select(best.light_index);else selected=best.light_index;mode='plane';}
 beginGroup();drag={startX:x,startY:y,t,mode,a,b};canvas.setPointerCapture(e.pointerId);refresh();
});
canvas.addEventListener('pointermove',e=>{if(!drag)return;const r=canvas.getBoundingClientRect(),dx=e.clientX-r.left-drag.startX,dy=e.clientY-r.top-drag.startY;const delta={};if(drag.mode==='plane'||drag.mode===drag.a)delta[drag.a]=dx/drag.t.scale;if(drag.mode==='plane'||drag.mode===drag.b)delta[drag.b]=-dy/drag.t.scale;translateGroup(delta);});
canvas.addEventListener('pointerup',()=>{if(drag){drag=null;finishGroup();}});
canvas.addEventListener('pointercancel',cancelGroup);
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&drag)cancelGroup();});
$('download').onclick=()=>{const csv='light_index,x,y,z\n'+points.map(p=>[p.light_index,p.x,p.y,p.z].join(',')).join('\n')+'\n';const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));link.download='final_coords.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);};
$('save').onclick=async()=>{const submitted=clone(points);$('save').disabled=true;try{const response=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-Editor-Token':token},body:JSON.stringify({points:submitted,revision})});const data=await response.json();if(!response.ok)throw Error(data.error);revision=data.revision;saved=submitted;notice(`Saved both local CSVs. Backup: ${data.backup}. Upload separately with ./scripts/pi-sync.sh push.`);updateInfo();}catch(e){notice(`Save failed: ${e.message}`);}finally{$('save').disabled=false;}};
window.addEventListener('beforeunload',e=>{if(dirty()){e.preventDefault();e.returnValue='';}});
new ResizeObserver(()=>drawPlane()).observe(canvas);
(async()=>{try{const response=await fetch('/api/state');if(!response.ok)throw Error('Could not load coordinates');const data=await response.json();points=data.points.sort((a,b)=>a.light_index-b.light_index);saved=clone(points);selected=points[0].light_index;selection=new Set([selected]);revision=data.revision;token=data.token;span=Math.max(...['x','y','z'].map(a=>Math.max(...points.map(p=>p[a]))-Math.min(...points.map(p=>p[a]))));refresh();}catch(e){notice(`Editor could not start: ${e.message}`);}})();

// Expand the whole panel so its view controls remain available. Escape is handled
// by the browser; fullscreenchange keeps button state and drawing sizes in sync.
for(const button of document.querySelectorAll('.fullscreen-toggle')){
 button.onclick=async()=>{
  const panel=$(button.dataset.view);
  try{
   if(document.fullscreenElement===panel)await document.exitFullscreen();
   else if(panel.requestFullscreen)await panel.requestFullscreen();
   else notice('Fullscreen is not supported by this browser.');
  }catch(error){notice(`Could not enter fullscreen: ${error.message}`);}
 };
}
document.addEventListener('fullscreenchange',()=>{
 for(const button of document.querySelectorAll('.fullscreen-toggle')){
  const active=document.fullscreenElement===$(button.dataset.view);
  button.textContent=active?'Exit fullscreen':'Fullscreen';
  button.setAttribute('aria-expanded',String(active));
  button.setAttribute('aria-label',`${active?'Exit':'Expand'} ${button.dataset.view==='threeView'?'3D':'projection'} view fullscreen`);
 }
 requestAnimationFrame(()=>{window.editor3D?.resize();drawPlane();});
});

// Screen-space selection works identically in each view and never edits coordinates.
let boxGesture=null;
const marquee=document.createElement('div');marquee.className='selection-marquee';
function cancelBox(){marquee.remove();boxGesture=null;}
function setBoxMode(enabled){
 cancelBox();boxMode=enabled;window.editor3D?.setBoxMode(enabled);
 canvas.style.cursor=enabled?'crosshair':'';
 for(const button of document.querySelectorAll('.box-select-toggle')){
  button.setAttribute('aria-pressed',String(enabled));
  button.textContent=enabled?'Done selecting':'Select failures in box';
 }
 drawPlane();
 if(enabled)notice('Drag a rectangle to select red failures and orange boundary warnings. Click any LED to select it alone. Switch off this mode to move the selection.');
}
for(const button of document.querySelectorAll('.box-select-toggle'))button.onclick=()=>setBoxMode(!boxMode);
function screenPoints(view){
 if(view==='3d')return points.map(p=>({id:p.light_index,...window.editor3D.project(p)})).filter(p=>p.visible);
 const r=canvas.getBoundingClientRect(),t=transform();return points.map(p=>{const [x,y]=pixel(p,t);return {id:p.light_index,x:x+r.left,y:y+r.top};});
}
function installBoxSelection(surface,view){
 surface.addEventListener('pointerdown',e=>{
  if(!boxMode||e.button!==0)return;e.stopImmediatePropagation();e.preventDefault();
  boxGesture={surface,view,pointerId:e.pointerId,x:e.clientX,y:e.clientY,moved:false};surface.setPointerCapture(e.pointerId);
 },true);
 surface.addEventListener('pointermove',e=>{
  if(!boxMode)return;e.stopImmediatePropagation();
  const g=boxGesture;if(!g||g.surface!==surface||g.pointerId!==e.pointerId)return;
  if(Math.hypot(e.clientX-g.x,e.clientY-g.y)>4)g.moved=true;
  if(!g.moved)return;
  surface.parentElement.append(marquee);
  Object.assign(marquee.style,{left:Math.min(g.x,e.clientX)+'px',top:Math.min(g.y,e.clientY)+'px',width:Math.abs(e.clientX-g.x)+'px',height:Math.abs(e.clientY-g.y)+'px'});
 },true);
 surface.addEventListener('pointerup',e=>{
  if(!boxMode)return;e.stopImmediatePropagation();
  const g=boxGesture;if(!g||g.surface!==surface||g.pointerId!==e.pointerId)return;
  cancelBox();const projected=screenPoints(view);
  if(!g.moved){const hit=projected.map(p=>({...p,d:Math.hypot(p.x-e.clientX,p.y-e.clientY)})).filter(p=>p.d<=14).sort((a,b)=>a.d-b.d)[0];if(hit)select(hit.id);return;}
  const failing=new Set(checks.filter(c=>c.status==='fail'||c.status==='boundary').map(c=>c.id));
  const ids=projected.filter(p=>failing.has(p.id)&&p.x>=Math.min(g.x,e.clientX)&&p.x<=Math.max(g.x,e.clientX)&&p.y>=Math.min(g.y,e.clientY)&&p.y<=Math.max(g.y,e.clientY)).map(p=>p.id);
  if(!ids.length){notice('No failing LEDs in that rectangle. Selection unchanged.');return;}
  selection=new Set(ids);selected=ids[0];refresh();notice(`Selected ${ids.length} failing LEDs, including boundary warnings. Switch off box selection to drag their handles.`);
 },true);
 surface.addEventListener('pointercancel',()=>{if(boxGesture?.surface===surface)cancelBox();},true);
 surface.addEventListener('lostpointercapture',()=>{if(boxGesture?.surface===surface)cancelBox();});
}
installBoxSelection(canvas,'plane');
function install3DBox(){installBoxSelection(window.editor3D.renderer.domElement,'3d');window.editor3D.setBoxMode(boxMode);}
if(window.editor3D)install3DBox();else window.addEventListener('editor3d-ready',install3DBox,{once:true});
window.addEventListener('keydown',e=>{if(e.key==='Escape')cancelBox();});

for(const button of document.querySelectorAll('.view-layout button')){
 button.onclick=()=>{
  cancelBox();
  const layout=button.dataset.layout;
  document.querySelector('.views').dataset.layout=layout;
  $('threeView').hidden=layout==='projection';
  $('projectionView').hidden=layout==='three';
  for(const option of document.querySelectorAll('.view-layout button'))option.setAttribute('aria-pressed',String(option===button));
  requestAnimationFrame(()=>{window.editor3D?.resize();drawPlane();});
 };
}

let activeView='threeView';
for(const id of ['threeView','projectionView']){
 $(id).addEventListener('pointerenter',()=>{activeView=id;});
 $(id).addEventListener('focusin',()=>{activeView=id;});
}
$('shortcuts').onclick=()=>{if(!$('shortcutHelp').open)$('shortcutHelp').showModal();};
for(const [id,key] of Object.entries({nextFailure:'N',average:'A',previous:'[',next:']',fit:'H',undo:'Control+Z Meta+Z',redo:'Control+Shift+Z Meta+Shift+Z',save:'Control+S Meta+S',shortcuts:'Shift+/'})){
 $(id).setAttribute('aria-keyshortcuts',key);$(id).title=`Keyboard: ${key}`;
}
window.addEventListener('keydown',e=>{
 const target=e.target;
 if(e.defaultPrevented||e.isComposing||target.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"])')||$('shortcutHelp').open||!points.length)return;
 const key=e.key.toLowerCase(),command=e.ctrlKey||e.metaKey;
 let action;
 if(!e.altKey&&command){
  if(key==='z')action=()=>$(e.shiftKey?'redo':'undo').click();
  else if(key==='y'&&!e.shiftKey)action=()=>$('redo').click();
  else if(key==='s'&&!e.shiftKey)action=()=>$('save').click();
 }else if(!e.altKey&&!command){
  if(key==='?')action=()=>$('shortcuts').click();
  else if(key==='n')action=()=>{
   if(!e.shiftKey){$('nextFailure').click();return;}
   const ids=checks.filter(c=>c.status==='fail').map(c=>c.id);
   if(ids.length)select(ids.filter(id=>id<selected).at(-1)??ids.at(-1));else notice('No failures outside boundary regions.');
  };
  else if(!e.shiftKey){
   const buttons={'[':'previous',']':'next',a:'average',h:'fit'};
   if(buttons[key])action=()=>$(buttons[key]).click();
   else if(key==='b')action=()=>setBoxMode(!boxMode);
   else if(key==='p')action=()=>{const plane=$('plane');plane.selectedIndex=(plane.selectedIndex+1)%plane.options.length;plane.onchange();};
   else if(['1','2','3'].includes(key))action=()=>{if(document.fullscreenElement)return;document.querySelector(`.view-layout button[data-layout="${{1:'both',2:'three',3:'projection'}[key]}"]`).click();};
   else if(key==='f')action=()=>{
    const view=document.fullscreenElement?.id||($(activeView).hidden?(activeView==='threeView'?'projectionView':'threeView'):activeView);
    document.querySelector(`[data-view="${view}"]`).click();
   };
  }
 }
 if(!action)return;e.preventDefault();
 if(e.repeat||groupDrag||boxGesture)return;
 action();
});

function refitViews(){fitPlane();window.editor3D?.reframe();}
for(const button of document.querySelectorAll('[data-invert-axis]')){
 button.onclick=()=>{
  if(!points.length||groupDrag||boxGesture)return;
  const axis=button.dataset.invertAxis;
  stash();history[history.length-1].refit=true;
  for(const p of points)p[axis]=-p[axis];
  refitViews();refresh();
  notice(`Inverted ${axis.toUpperCase()} for all ${points.length} LEDs. Undo to revert, or Save coordinates to keep this layout.`);
 };
}
