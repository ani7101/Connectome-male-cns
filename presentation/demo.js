"use strict";
const $ = id => document.getElementById(id);
let times = traces.time_s, start = times[0], end = times.at(-1);
let time = start, playing = false, previous, selected = 0;
const records = [traces.fly_trace, ...traces.individual];
const plots = [
  {id:"recorded", value:"realValue", min:-.05, max:.2, digits:3},
  {id:"model", value:"simValue", min:12.6, max:14, digits:2}
];
const x = t => 48 + 344 * (t-start)/(end-start);
function chart(plot) {
  const {id,min,max,values} = plot;
  plot.y = v => 104 - (v-min)*94/(max-min);
  const points = times.map((t,i) => [x(t),plot.y(values[i])]);
  const path = "M"+points.join(" L");
  const lines = [max,(min+max)/2,min].map(v =>
    `<path d="M48 ${plot.y(v)}h344" stroke="#2a3845" stroke-dasharray="3 4"/>
    <text x="40" y="${plot.y(v)+4}" text-anchor="end">${Number(v.toFixed(3))}</text>`).join("");
  $(id).innerHTML = `<svg viewBox="0 0 400 124" preserveAspectRatio="none" role="img" aria-label="${id} response from minus 0.88 to plus 0.88 seconds">
    <defs><linearGradient id="${id}fill" x2="0" y2="1"><stop stop-color="var(--accent)" stop-opacity=".24"/><stop offset="1" stop-color="var(--accent)" stop-opacity="0"/></linearGradient></defs>
    <rect x="220" y="9" width="172" height="96" fill="#ffb779" opacity=".045"/>
    ${lines}<path d="M220 9V105" stroke="#ffb779" stroke-dasharray="4 4"/>
    <path d="${path} V105H48Z" fill="url(#${id}fill)"/>
    <path d="${path}" stroke="var(--accent)" stroke-width="2.4" fill="none" stroke-linejoin="round"/>
    ${points.map(([a,b])=>`<circle cx="${a}" cy="${b}" r="2.6" fill="var(--accent)"/>`).join("")}
    <path class="cursor" stroke="white" opacity=".7" d="M0 8V106"/>
    <circle class="marker" r="5" fill="var(--accent)" stroke="white" stroke-width="2"/>
    <text x="48" y="122">−0.88 s</text><text x="220" y="122" text-anchor="middle">0 s</text><text x="392" y="122" text-anchor="end">+0.88 s</text>
    </svg>`;
  plot.cursor = $(id).querySelector(".cursor");
  plot.marker = $(id).querySelector(".marker");
}
function choose(index){
  selected=index;
  $("subject").textContent=index ? "Fly "+index : "3 flies";
  [...$("tabs").children].forEach((b,i)=>b.setAttribute("aria-pressed",i===index));
  plots[0].values=records[selected];
  chart(plots[0]);
  render();
}
["Mean","Fly 1","Fly 2","Fly 3"].forEach((label,index)=>{
  const tab=document.createElement("button");
  tab.textContent=label;
  tab.onclick=()=>choose(index);
  $("tabs").append(tab);
});
plots[1].values=traces.model_trace;
chart(plots[1]);
const air=Array.from({length:38},(_,i)=>{
  const particle=document.createElementNS("http://www.w3.org/2000/svg","circle");
  particle.setAttribute("r",.7+i%4*.38);
  $("air").append(particle);
  return particle;
});
function render(){
  const paired=task!=="imaging";
  const control=paired && arm==="blank";
  const active=time>=0 && !control;
  const odor=active && (!paired || task==="vinegar");
  $("phase").classList.toggle("odor",active);
  $("phase").lastElementChild.textContent=control?"Blank control":!active?"Baseline":
    paired?$("armName").textContent:"Vinegar pulse";
  $("air").setAttribute("fill",odor?"#ffb76a":"#97e9ff");
  air.forEach((particle,i)=>{
    const f=((time-start)*4+i*.618)%1;
    particle.setAttribute("cx",158+66*f);
    particle.setAttribute("cy",206+Math.sin(i*89+f*3)*(5+17*f)-6*f);
    particle.setAttribute("opacity",Math.sin(Math.PI*f)*(odor?.97:.52));
  });
  $("scan").setAttribute("opacity",.35+.23*Math.cos(time*54));
  $("clock").textContent=(time<-.005?"−":time>.005?"+":"")+Math.abs(time).toFixed(2)+" s";
  $("scrub").value=Math.round(time*1e6);
  $("scrub").setAttribute("aria-valuetext",$("clock").textContent);
  if(paired) return showRates(active);
  const i=Math.max(1,times.findIndex(t=>t>=time));
  const fraction=(time-times[i-1])/(times[i]-times[i-1]);
  for(const p of plots){
    const v=p.values[i-1]+(p.values[i]-p.values[i-1])*fraction;
    p.cursor.setAttribute("transform",`translate(${x(time)} 0)`);
    p.marker.setAttribute("cx",x(time));
    p.marker.setAttribute("cy",p.y(v));
    $(p.value).textContent=v.toFixed(p.digits);
  }
}
let frame;
function tick(now){
  // rAF passes the frame's start time, which can precede the performance.now() taken on Play.
  // A negative first step pushed time below start, so paired views indexed bin -1 and threw.
  time=Math.min(end,Math.max(start,time+Math.max(0,now-previous)*Number($("speed").value)/1000));
  previous=now;
  render();
  if(time>=end) setPlaying(false);
  else frame=requestAnimationFrame(tick);
}
function setPlaying(run){
  cancelAnimationFrame(frame);
  playing=run;
  $("symbol").setAttribute("d",run?"M6 5h4v14H6ZM14 5h4v14h-4Z":"M7 4L20 12L7 20Z");
  $("play").setAttribute("aria-label",run?"Pause":"Play");
  if(run){
    if(time>=end) time=start;
    previous=performance.now();
    frame=requestAnimationFrame(tick);
  }
}
function seek(t){setPlaying(false);time=t;render()}
$("play").onclick=()=>setPlaying(!playing);
$("reset").onclick=()=>seek(start);
$("onset").onclick=()=>seek(0);
$("scrub").oninput=e=>seek(e.target.value/1e6);
$("labels").onclick=()=>{
  const visible=$("labels").getAttribute("aria-pressed")==="true";
  $("labels").setAttribute("aria-pressed",!visible);
  $("screenLabels").style.display=$("guides").style.display=visible?"none":"";
};
$("about").onclick=()=>{setPlaying(false);$("methods").showModal()};
$("expand").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
if(!document.fullscreenEnabled) $("expand").style.display="none";
// Space always plays or pauses, as in media players; Enter still activates a focused button.
// A clicked tab keeps focus and turns :focus-visible on the next key press, so deferring to
// it made Space re-click the tab, which stops and resets playback. Swallowing the keyup
// cancels the browser's native Space activation of the focused button.
let spaceHandled=false;
document.addEventListener("keyup",e=>{
  if(e.code==="Space"&&spaceHandled){e.preventDefault();spaceHandled=false;}
});
document.addEventListener("keydown",e=>{
  if($("methods").open||e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==="SELECT")return;
  if(e.code==="Space"){
    e.preventDefault();
    if(!e.repeat){spaceHandled=true;setPlaying(!playing);}
  } else if(e.code==="KeyR")seek(start);
  else if(e.code==="KeyF")$("expand").click();
  else if(e.code==="ArrowRight"||e.code==="ArrowLeft"){
    e.preventDefault();
    seek(e.code==="ArrowRight"?(times.find(t=>t>time)??end):([...times].reverse().find(t=>t<time)??start));
  }
});
for(const button of $("experiments").children){
  button.onclick=()=>experiment(button.dataset.task);
}
experiment("imaging");
