const data={
"cartpole-swingup":{fail:[42,44,57],reward:[242,1,754]},
"walker-walk":{fail:[55,0,0],reward:[229,982,972]},
"cheetah-run":{fail:[22,22,0],reward:[12,30,840]},
"finger-spin":{fail:[68,0,0],reward:[360,942,927]},
"reacher-easy":{fail:[22,5,4],reward:[0,978,985]},
"cup-catch":{fail:[60,1,7],reward:[464,868,974]},
"pendulum-swingup":{fail:[8,4,18],reward:[0,846,890]},
"hopper-stand":{fail:[79,9,4],reward:[0,492,729]}
};
const sizes=["1M","48M","317M"];
const task=document.querySelector("#task");
function renderBars(id,values,max){const root=document.querySelector(id);root.innerHTML="";values.forEach((v,i)=>{const row=document.createElement("div");row.className="bar-row";const label=document.createElement("span");label.className="bar-label";label.textContent=sizes[i];const track=document.createElement("div");track.className="track";const fill=document.createElement("div");fill.className="fill";fill.style.width=(v/max*100)+"%";track.append(fill);const value=document.createElement("b");value.className="bar-value";value.textContent=id==="#failure-chart"?v+"%":v;row.append(label,track,value);root.append(row);});}
function update(){const d=data[task.value];renderBars("#failure-chart",d.fail,100);renderBars("#return-chart",d.reward,1000);const worst=d.fail.indexOf(Math.max(...d.fail));const best=d.fail.indexOf(Math.min(...d.fail));const root=document.querySelector("#insight");root.innerHTML="<strong>"+task.value+"</strong>：在这组诊断中，"+sizes[worst]+" 的三步预测最常输给静止基线（"+d.fail[worst]+"%）；"+sizes[best]+" 最低（"+d.fail[best]+"%）。但评估回报分别为 "+d.reward.join(" / ")+"，说明局部预测诊断不能直接替代任务表现。";}
task.addEventListener("change",update);update();