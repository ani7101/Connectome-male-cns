"use strict";
const tasks = {
  imaging: ["The vinegar response","Tracking odor-evoked activity in the mushroom body’s γ lobes","Vinegar pulse"],
  vinegar: ["Vinegar odor","Olfactory receptor neurons → γ Kenyon cells and MBONs","Vinegar"],
  looming_threat: ["Looming threat","Expanding visual cue → LPLC2 → escape descending neurons","Looming disk"],
  female_fly: ["Courtship cues","Female target and arousal → LC10a and pC1 → approach readout","Both cues"]
};
let task, arm, comparison;
const step = conditions.bin_ms/1000;
const before = conditions.onset_ms/conditions.bin_ms;
const binTimes = Array.from({length:conditions.tasks.vinegar.blank.length+1},(_,i)=>
  (i-before)*conditions.bin_ms/1000);
const secondsLabel=t=>(t>0?"+":t<0?"−":"")+Math.abs(t).toFixed(2)+" s";
const pairedSplit=100*before/(binTimes.length-1)+"%";
const imagingSource = document.querySelector("footer span").innerHTML;
const odorDescription = document.querySelector(".scene").getAttribute("aria-label");
function experiment(name){
  setPlaying(false);
  task=name;
  const paired=name!=="imaging", screen=paired && name!=="vinegar";
  const [title,subtitle]=tasks[name];
  document.title="FlyScope · "+title;
  document.querySelector("h1").textContent=title;
  document.querySelector(".heading p").textContent=subtitle;
  document.querySelector(".scene").setAttribute("aria-label",screen?"Male fruit fly facing a visual display":odorDescription);
  document.querySelector("footer span").innerHTML=paired?"Synthetic network · 150 neurons · 50 ms bins":imagingSource;
  for(const button of $("experiments").children) button.setAttribute("aria-pressed",button.dataset.task===task);
  $("imaging").hidden=$("recordMethods").hidden=paired;
  $("paired").hidden=$("modelMethods").hidden=!paired;
  $("display").hidden=!screen;
  $("rig").hidden=screen;
  $("odorRig").style.display=screen?"none":"";
  times=paired?binTimes:traces.time_s;
  start=time=times[0];
  end=times.at(-1);
  $("scrub").min=Math.round(start*1e6);
  $("scrub").max=Math.round(end*1e6);
  document.querySelector(".track").style.setProperty("--split",paired?pairedSplit:"50%");
  document.querySelector(".ticks span").textContent=paired?secondsLabel(binTimes[0]):"−0.88 s";
  document.querySelector(".ticks span:last-child").textContent=paired?secondsLabel(binTimes.at(-1)):"+0.88 s";
  document.querySelector(".phases span").textContent=screen?"Baseline":"Control air";
  if(paired){
    $("arms").replaceChildren();
    const names={blank:"Blank",stimulus:tasks[name][2],visual:"Visual only",arousal:"Arousal only"};
    for(const key of Object.keys(conditions.tasks[task])){
      const button=document.createElement("button");
      button.textContent=names[key];
      button.dataset.key=key;
      button.onclick=()=>condition(key);
      $("arms").append(button);
    }
    condition("stimulus");
  }else{
    $("onset").textContent="0 s · Odor onset";
    document.querySelector(".phases span:last-child").textContent="Apple cider vinegar";
    choose(selected);
  }
}
function condition(key){
  arm=key;
  for(const button of $("arms").children) button.setAttribute("aria-pressed",button.dataset.key===key);
  // In blank mode retain the previous test trace as a reference.
  if(key!=="blank") comparison=key;
  const label=$("arms").querySelector('[data-key="'+comparison+'"]').textContent;
  $("armName").textContent=label;
  $("onset").textContent=key==="blank"?"0 s · Reference":"0 s · Onset";
  document.querySelector(".phases span:last-child").textContent=key==="blank"?"Blank control":label;
  $("paired").classList.toggle("control",key==="blank");
  const data=conditions.tasks[task], test=data[comparison];
  const difference=test.slice(before).reduce((sum,v,i)=>sum+v-data.blank[before+i],0)/(test.length-before);
  $("delta").textContent=(difference>=0?"+":"")+(Math.round(difference*1e7)/1e7).toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2})+" Hz";
  drawRates(data.blank,test);
  render();
}
function drawRates(blank,test){
  const x=i=>34+345*i/blank.length, y=v=>153-(v-10)*14;
  const path=values=>values.map((v,i)=>(i?"V":"M"+x(0)+" ")+y(v)+"H"+x(i+1)).join("");
  $("comparison").innerHTML=`<svg viewBox="0 0 390 180" preserveAspectRatio="none" role="img" aria-label="Mean blank and stimulus rates in Hz">
    <rect x="${x(before)}" y="12" width="${x(blank.length)-x(before)}" height="141" fill="#ffb779" opacity=".05"/>
    ${[10,12,14,16,18,20].map(v=>`<path d="M34 ${y(v)}h345" stroke="#334353" stroke-dasharray="3 4"/><text x="26" y="${y(v)+4}" text-anchor="end">${v}</text>`).join("")}
    <path d="M${x(before)} 10V155" stroke="#ffb779" stroke-dasharray="4 3"/>
    <path d="${path(test)}" stroke="var(--violet)" fill="none" stroke-width="2.4"/>
    <path d="${path(blank)}" stroke="var(--mint)" fill="none" stroke-width="2.2" stroke-dasharray="5 2"/>
    <path id="position" stroke="white" opacity=".8" d="M0 10V155"/>
    <text x="34" y="175">${secondsLabel(binTimes[0])}</text><text x="${x(before)}" y="175" text-anchor="middle">0 s</text><text x="379" y="175" text-anchor="end">${secondsLabel(binTimes.at(-1))}</text>
  </svg>`;
}
function showRates(active){
  const data=conditions.tasks[task];
  const i=Math.max(0,Math.min(data.blank.length-1,Math.floor((time-start)/step+1e-8)));
  $("blankRate").textContent=data.blank[i].toFixed(2);
  $("stimRate").textContent=data[comparison][i].toFixed(2);
  $("position").setAttribute("transform",`translate(${34+345*(time-start)/(end-start)} 0)`);
  const progress=Math.max(0,time/end);
  $("disk").setAttribute("r",active && task==="looming_threat"?14+116*progress:0);
  const target=active && task==="female_fly" && arm!=="arousal";
  $("target").style.display=target?"":"none";
  $("target").setAttribute("transform",`translate(${99+151*progress} ${224+16*Math.sin(6*progress)})`);
}
