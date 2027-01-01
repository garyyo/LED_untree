import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
import {TransformControls} from './vendor/TransformControls.js';

const container=document.getElementById('plot');
const renderer=new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setClearColor('#121b29');
renderer.domElement.setAttribute('aria-label','3D LED layout with draggable XYZ handles');
renderer.domElement.style.touchAction='none';
container.append(renderer.domElement);
// Screen-space rings remain visible even when another point is in front.
const neighborOverlay=document.createElement('div');neighborOverlay.className='neighbor-overlay';container.append(neighborOverlay);
let neighborMarkers=[];
function updateNeighborMarkers(points,active){
 neighborMarkers=points.filter(p=>Math.abs(p.light_index-active)===1).map(p=>{
  const element=document.createElement('span');element.className='neighbor-ring';element.dataset.led=p.light_index;
  element.dataset.direction=p.light_index<active?'previous':'next';
  const label=document.createElement('span');label.textContent=p.light_index;element.append(label);
  return {point:p,element};
 });
 neighborOverlay.replaceChildren(...neighborMarkers.map(m=>m.element));
}
function positionNeighborMarkers(){
 const {width,height}=container.getBoundingClientRect();
 for(const {point,element} of neighborMarkers){const v=toWorld(point).project(camera);
  element.hidden=v.z< -1||v.z>1||Math.abs(v.x)>1||Math.abs(v.y)>1;
  element.style.left=((v.x+1)*width/2)+'px';element.style.top=((1-v.y)*height/2)+'px';
 }
}
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(42,1,.001,100);
camera.position.set(1.8,1.25,2.2);
const orbit=new OrbitControls(camera,renderer.domElement);
orbit.enableDamping=false;
const anchor=new THREE.Object3D();scene.add(anchor);
const transform=new TransformControls(camera,renderer.domElement);
transform.setMode('translate');transform.setSpace('world');transform.setSize(.85);
scene.add(transform.getHelper());
const axesHelper=new THREE.AxesHelper(.25);axesHelper.position.set(-.65,-.65,-.65);scene.add(axesHelper);
const geometry=new THREE.BufferGeometry();
const cloud=new THREE.Points(geometry,new THREE.PointsMaterial({size:6,sizeAttenuation:false,vertexColors:true}));scene.add(cloud);
const selectionGeometry=new THREE.BufferGeometry();
const selectedCloud=new THREE.Points(selectionGeometry,new THREE.PointsMaterial({size:10,sizeAttenuation:false,color:'#ffffff',depthTest:false}));selectedCloud.renderOrder=5;scene.add(selectedCloud);
const lines=new THREE.LineSegments(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:'#52657d',transparent:true,opacity:.65}));scene.add(lines);
let ids=[],scale=1,origin=new THREE.Vector3(),initialized=false,dragStart=null,moving=false,callbacks={},lastPointer=null;
function toWorld(p){return new THREE.Vector3((p.x-origin.x)/scale,(p.y-origin.y)/scale,(p.z-origin.z)/scale);}
function resize(){const {width,height}=container.getBoundingClientRect();if(!width||!height)return;renderer.setSize(width,height);camera.aspect=width/height;camera.updateProjectionMatrix();render();}
function render(){renderer.render(scene,camera);positionNeighborMarkers();}
const api={
 update(points,selection,colors,handlers,active){
  callbacks=handlers;ids=points.map(p=>p.light_index);updateNeighborMarkers(points,active);
  if(!initialized){const bounds=new THREE.Box3().setFromPoints(points.map(p=>new THREE.Vector3(p.x,p.y,p.z)));bounds.getCenter(origin);const size=bounds.getSize(new THREE.Vector3());scale=Math.max(size.x,size.y,size.z,1);initialized=true;}
  const positions=[],rgb=[],chosen=[],segments=[];let previous;
  points.forEach((p,i)=>{const w=toWorld(p);positions.push(w.x,w.y,w.z);const c=new THREE.Color(colors[i]);rgb.push(c.r,c.g,c.b);if(selection.includes(p.light_index))chosen.push(w.x,w.y,w.z);if(previous&&previous.id+1===p.light_index)segments.push(...previous.w.toArray(),...w.toArray());previous={id:p.light_index,w};});
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.Float32BufferAttribute(rgb,3));geometry.computeBoundingSphere();
  selectionGeometry.setAttribute('position',new THREE.Float32BufferAttribute(chosen,3));selectionGeometry.computeBoundingSphere();
  lines.geometry.setAttribute('position',new THREE.Float32BufferAttribute(segments,3));lines.geometry.computeBoundingSphere();
  if(!moving&&chosen.length){anchor.position.set(0,0,0);for(let i=0;i<chosen.length;i+=3)anchor.position.add(new THREE.Vector3(chosen[i],chosen[i+1],chosen[i+2]));anchor.position.multiplyScalar(3/chosen.length);transform.attach(anchor);}
  render();
 },resize,
 reframe(){initialized=false;},
 setBoxMode(enabled){orbit.enabled=!enabled;transform.enabled=!enabled;transform.getHelper().visible=!enabled;renderer.domElement.style.cursor=enabled?'crosshair':'';render();},
 // Exposed for deterministic browser checks of screen-space handle locations.
 project(p){const v=toWorld(p).project(camera);const r=container.getBoundingClientRect();return {x:r.left+(v.x+1)*r.width/2,y:r.top+(1-v.y)*r.height/2,visible:v.z>=-1&&v.z<=1};},
 get camera(){return camera;},get transform(){return transform;},get anchor(){return anchor;},get scale(){return scale;},get renderer(){return renderer;}
};
transform.addEventListener('dragging-changed',e=>{orbit.enabled=!e.value;});
transform.addEventListener('mouseDown',()=>{moving=true;dragStart=anchor.position.clone();callbacks.begin?.();});
transform.addEventListener('objectChange',()=>{if(!moving||!dragStart)return;const delta=anchor.position.clone().sub(dragStart).multiplyScalar(scale);callbacks.move?.({x:delta.x,y:delta.y,z:delta.z});render();});
transform.addEventListener('mouseUp',()=>{if(moving){moving=false;dragStart=null;callbacks.end?.();}render();});
transform.addEventListener('change',render);orbit.addEventListener('change',render);
// Picking is separate from the drag-control pointer listener. Never change the
// selection after a handle drag or a camera orbit.
renderer.domElement.addEventListener('pointerdown',e=>{lastPointer={x:e.clientX,y:e.clientY,handle:!!transform.axis};},true);
renderer.domElement.addEventListener('pointerup',e=>{
 if(!lastPointer)return;const start=lastPointer;lastPointer=null;
 if(start.handle||moving||Math.hypot(start.x-e.clientX,start.y-e.clientY)>4)return;
 const rect=renderer.domElement.getBoundingClientRect();const ray=new THREE.Raycaster();
 ray.params.Points.threshold=.012;ray.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),camera);
 const hits=ray.intersectObject(cloud).sort((a,b)=>a.distanceToRay-b.distanceToRay);
 if(hits.length)callbacks.select?.(ids[hits[0].index],e.shiftKey||e.ctrlKey||e.metaKey);
});
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&moving){transform.reset();moving=false;dragStart=null;orbit.enabled=true;callbacks.cancel?.();render();}});
new ResizeObserver(resize).observe(container);
window.editor3D=api;window.dispatchEvent(new Event('editor3d-ready'));resize();
