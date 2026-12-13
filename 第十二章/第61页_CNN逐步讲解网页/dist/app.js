'use strict';
const C=window.CNN,$=id=>document.getElementById(id);
const num=v=>Math.abs(v)<.00005?'0':Math.abs(v)>=1000?v.toExponential(2):Number(v.toFixed(3)).toString();
const shapeText=x=>Array.isArray(x[0])?C.shape(x).join(' × '):x.length+' 维向量';
const labels=['狗','猫','船','鸟'];
const steps=[
 {short:'输入图像',sub:'INPUT',title:'输入：把图像表示成数值',heading:'图像是一张数字网格',text:'真实图像由像素组成。为看清计算，本例用 14 × 14 的灰度图表示小船轮廓，每个像素的取值在 0 到 1 之间。',formula:'X ∈ ℝ<sup>14×14×1</sup>',note:'H × W × C 分别表示高度、宽度和通道数。这里 C = 1；彩色 RGB 图像通常有 3 个输入通道。',input:'x',output:'x',params:'0',info:'像素的空间位置'},
 {short:'卷积 1',sub:'CONV',title:'第 1 次卷积：扫描局部模式',heading:'一个窗口，算出一个响应',text:'3 × 3 卷积核在输入上滑动。每个窗口内逐元素相乘再求和，并加上偏置，得到输出特征图中的一个数。两个卷积核产生两个输出通道。',formula:'Y<sub>o,i,j</sub> = b<sub>o</sub> + Σ<sub>c,u,v</sub> K<sub>o,c,u,v</sub>X<sub>c,i+u,j+v</sub>',note:'同一个卷积核在所有位置重复使用。本例步长 1、无填充、膨胀率 1。采用深度学习中常用的不翻转卷积核的互相关运算。',input:'x',output:'c1',params:'(3 × 3 × 1 + 1) × 2 = 20',info:'局部方向与边缘'},
 {short:'ReLU 1',sub:'ACTIVATION',title:'ReLU：保留正响应',heading:'逐个像素加入非线性',text:'对卷积输出中的每一个数应用 ReLU：负值变为 0，正值保持不变。高度、宽度和通道数都不改变。',formula:'A<sub>i,j</sub> = max(0, Y<sub>i,j</sub>)',note:'卷积本身是仿射运算。加入非线性后，多层网络才能表达更复杂的关系。可选择负响应位置，观察它被置零。',input:'c1',output:'a1',params:'0',info:'局部特征的正响应'},
 {short:'池化 1',sub:'MAX POOL',title:'第 1 次池化：压缩空间',heading:'在每个局部区域保留最大值',text:'每个通道分别进行 2 × 2 最大池化，步长为 2。窗口中的四个数，只保留其中最大的一个。空间尺寸减半，通道数不变。',formula:'P<sub>c,i,j</sub> = max A<sub>c,2i+u,2j+v</sub><span class="formula-row">u, v ∈ {0,1}</span>',note:'池化不使用可学习的权重。绿色边框标出当前窗口中的最大值；多个数并列最大时，输出值仍然唯一。',input:'a1',output:'p1',params:'0',info:'局部最强响应'},
 {short:'卷积 2',sub:'CONV',title:'第 2 次卷积：组合多通道特征',heading:'一个输出通道，汇总所有输入通道',text:'这次输入有两个通道。一个输出卷积核包含两张 3 × 3 权重表，分别处理两个输入通道，再把两个通道的求和结果相加，最后只加一次偏置。',formula:'Y<sub>o,i,j</sub> = b<sub>o</sub> + Σ<sub>c=1</sub><sup>2</sup> Σ<sub>u,v</sub> K<sub>o,c,u,v</sub>P<sub>c,i+u,j+v</sub>',note:'切换“输入通道”只改变显示的权重切片；输出值始终包含两个输入通道的贡献。三个卷积核产生三个输出通道。',input:'p1',output:'c2',params:'(3 × 3 × 2 + 1) × 3 = 57',info:'多种局部特征的组合'},
 {short:'ReLU 2',sub:'ACTIVATION',title:'第 2 次 ReLU：继续引入非线性',heading:'让高层特征经过非线性变换',text:'第二次卷积后，再次逐元素应用 ReLU。每张特征图独立处理，不混合通道，也不改变形状。',formula:'A<sup>(2)</sup> = max(0, Y<sup>(2)</sup>)',note:'本例中的权重是固定的教学参数。真实网络通过训练来学习卷积核，而不是预先指定它检测哪一种物体。',input:'c2',output:'a2',params:'0',info:'更高层的正响应'},
 {short:'池化 2',sub:'MAX POOL',title:'第 2 次池化：形成紧凑表示',heading:'再压缩一次，保留三个通道',text:'三个 4 × 4 通道各自进行 2 × 2、步长 2 的最大池化，得到三个 2 × 2 特征图。一共剩下 12 个数。',formula:'4 × 4 × 3 → 2 × 2 × 3',note:'到这里，卷积与池化完成了图中的“特征提取”部分。空间尺寸在缩小，通道中保存了不同的特征响应。',input:'a2',output:'p2',params:'0',info:'紧凑的多通道特征'},
 {short:'展平',sub:'FLATTEN',title:'展平：把特征图排成向量',heading:'只改变排列，不进行学习',text:'按通道、行、列的顺序，把三个 2 × 2 特征图排成一个 12 维向量。数值保持原样，为全连接层准备输入。',formula:'2 × 2 × 3 → 12',note:'点击向量中的任意元素，可以追溯它来自哪张特征图、哪一行、哪一列。颜色对应原来的通道。',input:'p2',output:'flat',params:'0',info:'全部 12 个特征数值'},
 {short:'全连接 1',sub:'DENSE + ReLU',title:'第 1 层全连接：综合所有特征',heading:'每个单元都看见整个向量',text:'12 维特征向量与权重矩阵相乘，加上偏置，得到 6 个净输入；再通过 ReLU，形成分类所用的隐藏表示。',formula:'n = W<sub>1</sub>x + b<sub>1</sub><span class="formula-row">h = max(0,n), W<sub>1</sub> ∈ ℝ<sup>6×12</sup></span>',note:'与局部连接的卷积不同，全连接单元会使用输入向量的全部元素。点击右侧单元，查看它的完整加权求和。',input:'flat',output:'hidden',params:'(12 + 1) × 6 = 78',info:'面向分类的综合表示'},
 {short:'分类输出',sub:'DENSE + SOFTMAX',title:'第 2 层全连接：从得分到类别输出',heading:'为每个类别计算一个得分',text:'最后一层将 6 个隐藏特征映射为 4 个类别得分。作为教学补充，用 Softmax 将这些得分转换成和为 1 的输出，展示狗、猫、船、鸟四个类别。',formula:'z = W<sub>2</sub>h + b<sub>2</sub><span class="formula-row">p<sub>k</sub> = exp(z<sub>k</sub>) / Σ<sub>j</sub> exp(z<sub>j</sub>)</span>',note:'这里的参数没有经过训练，最高的输出只代表该组教学参数的计算结果，不代表模型具备真实识别能力。',input:'hidden',output:'probabilities',params:'(6 + 1) × 4 = 28',info:'四个归一化类别输出'}
];
let state={step:0,pattern:'boat',out:0,input:0,r:0,c:0,flat:0,unit:0,category:0,playing:false,scanning:false};
let data=C.run(state.pattern),lectureTimer=null,scanTimer=null;
const isConv=()=>state.step===1||state.step===4;
const isPool=()=>state.step===3||state.step===6;
const isMap=()=>state.step>=1&&state.step<=6;
function stop(){state.playing=false;state.scanning=false;clearTimeout(lectureTimer);clearTimeout(scanTimer);lectureTimer=scanTimer=null;}
function outputMap(){return data[steps[state.step].output][state.out];}
function chooseInteresting(){
  if(!isMap()){state.r=state.c=0;return;}
  const map=outputMap(),raw=data[steps[state.step].input][state.out],preferNegative=state.step===2||state.step===5;
  let best=-1,rr=0,cc=0;
  for(let r=0;r<map.length;r++)for(let c=0;c<map[0].length;c++){
    const value=preferNegative?Math.max(0,-raw[r][c]):Math.abs(map[r][c]);
    if(value>best){best=value;rr=r;cc=c;}
  }
  state.r=rr;state.c=cc;
}
function selectStep(n,keepPlaying=false){
  const wasPlaying=state.playing;if(!keepPlaying)stop();else{clearTimeout(scanTimer);state.scanning=false;}
  state.step=Math.max(0,Math.min(9,n));state.out=0;state.input=0;state.unit=0;chooseInteresting();render();
  if(keepPlaying&&wasPlaying&&state.step===9){state.playing=false;renderControls();}
}
const timing=kind=>({slow:kind==='layer'?4800:1100,normal:kind==='layer'?3300:600,fast:kind==='layer'?1700:240})[$('speed').value];
function layerTick(){if(!state.playing)return;if(state.step>=9){stop();renderControls();return;}selectStep(state.step+1,true);if(state.playing)lectureTimer=setTimeout(layerTick,timing('layer'));}
function togglePlay(){if(state.playing){stop();renderControls();return;}stop();if(state.step===9)selectStep(0);state.playing=true;renderControls();lectureTimer=setTimeout(layerTick,timing('layer'));}
function advanceWindow(){if(!isMap())return;const map=outputMap();state.c++;if(state.c>=map[0].length){state.c=0;state.r++;}if(state.r>=map.length)state.r=0;renderVisual();renderCalc();renderControls();}
function scanTick(){if(!state.scanning)return;advanceWindow();scanTimer=setTimeout(scanTick,timing('scan'));}
function toggleScan(){if(!isMap())return;if(state.scanning){stop();renderControls();return;}stop();state.scanning=true;renderControls();scanTimer=setTimeout(scanTick,timing('scan'));}
function getWindow(){const k=isConv()?3:isPool()?2:1,s=isPool()?2:1;return{r:state.r*s,c:state.c*s,k,s};}
function colors(v,maximum){if(Math.abs(v)<1e-9)return['#fff','#8191a4'];const alpha=.16+.76*Math.min(1,Math.abs(v)/Math.max(maximum,1e-9));return[v>=0?`rgba(61,120,196,${alpha})`:`rgba(192,57,43,${alpha})`,alpha>.62?'#fff':'#173856'];}
function grid(map,{role='input',label='',kernel=false,channel=0}={}){
  const max=Math.max(...map.flat().map(Math.abs),.001),w=getWindow(),all=$('numbers').checked;
  let html=`<div class="pixel-grid" role="group" aria-label="${label}" style="--cols:${map[0].length}">`;
  for(let r=0;r<map.length;r++)for(let c=0;c<map[0].length;c++){
    let inside=false,chosen=false,isMax=false;
    if(role==='output')chosen=r===state.r&&c===state.c;
    if(role==='input'&&isMap()){
      inside=r>=w.r&&r<w.r+w.k&&c>=w.c&&c<w.c+w.k;
      if(isPool()&&inside)isMax=Math.abs(map[r][c]-outputMap()[state.r][state.c])<1e-10;
    }
    if(role==='flat-input')chosen=state.flat===channel*4+r*2+c;
    const [bg,fg]=colors(map[r][c],max),show=all||inside||chosen||kernel;
    const cls=`pixel ${inside?'in-window':''} ${chosen?'selected focus-pixel':''} ${isMax?'is-max':''}`;
    const title=`${label}，第 ${r+1} 行，第 ${c+1} 列，值 ${num(map[r][c])}`;
    if(kernel)html+=`<span class="${cls}" style="--pixel-color:${bg};--pixel-text:${fg}" title="${title}">${num(map[r][c])}</span>`;
    else html+=`<button class="${cls}" style="--pixel-color:${bg};--pixel-text:${fg}" data-cell-role="${role}" data-r="${r}" data-c="${c}" data-channel="${channel}" aria-label="${title}" title="${title}">${show?num(map[r][c]):''}</button>`;
  }
  return html+'</div>';
}
function mapBlock(map,title,subtitle,opts){return`<div class="map-block"><div class="map-title">${title}</div><div class="map-subtitle">${subtitle}</div>${grid(map,{...opts,label:title})}</div>`;}
function vector(values,channelColors=false){return`<div class="vector-grid">${values.map((v,i)=>`<button class="value-chip ${channelColors?'c'+Math.floor(i/4):''} ${state.flat===i&&state.step===7?'selected':''}" data-flat="${i}" aria-label="向量第 ${i+1} 个元素，${num(v)}"><span>x${i+1}</span>${num(v)}</button>`).join('')}</div>`;}
function renderVisual(){
  const s=steps[state.step];let html='';$('visual').className='visual';
  if(state.step===0){
    $('visual').classList.add('input-view');
    html=mapBlock(data.x[0],'输入图像','14 × 14 × 1 · 灰度数值',{role:'raw'})+`<div class="input-explanation"><h3>把图像看作一个张量</h3><div class="input-equation">14 × 14 × 1</div><ul><li>高度与宽度各为 14 个像素。</li><li>一个通道保存灰度值。</li><li>数值 0 表示背景，1 表示明亮轮廓。</li></ul><p>可切换条纹或棋盘格，观察不同局部模式。</p></div>`;
    $('window-note').textContent='这是教学用的小尺寸网格，用于逐项展示运算；不是从课件照片直接提取的像素。';
  }else if(isMap()){
    const inputChannel=isConv()?state.input:state.out,inMap=data[s.input][inputChannel],outMap=outputMap();
    const inputTitle=`输入通道 ${inputChannel+1}`,outputTitle=`输出通道 ${state.out+1}`;
    html=mapBlock(inMap,inputTitle,`${inMap.length} × ${inMap[0].length}`,{role:'input'});
    if(isConv()){
      const K=(state.step===1?C.kernels1:C.kernels2)[state.out][state.input];
      html+=`<div class="operator"><span class="op-symbol" aria-hidden="true">×</span><div class="map-title">卷积核切片</div>${grid(K,{role:'kernel',label:'卷积核切片',kernel:true})}<span class="op-text">对应输入通道 ${state.input+1}<br>步长 1 · 无填充</span></div>`;
    }else html+=`<div class="operator"><span class="op-badge">${isPool()?'max':'ReLU'}</span><span class="op-text">${isPool()?'2 × 2 区域<br>步长 2':'max(0, x)<br>逐元素处理'}</span></div>`;
    html+=mapBlock(outMap,outputTitle,`${outMap.length} × ${outMap[0].length}`,{role:'output'});
    const w=getWindow();$('window-note').textContent=`当前输出：第 ${state.r+1} 行、第 ${state.c+1} 列 = ${num(outMap[state.r][state.c])}。输入区域从第 ${w.r+1} 行、第 ${w.c+1} 列开始，大小为 ${w.k} × ${w.k}。`;
  }else if(state.step===7){
    $('visual').classList.add('flatten-view');
    html=`<div class="mini-maps">${data.p2.map((map,ch)=>mapBlock(map,`通道 ${ch+1}`,'2 × 2',{role:'flat-input',channel:ch})).join('')}</div><span class="flatten-arrow" aria-hidden="true">→</span><div class="map-block"><div class="map-title">12 维向量</div><div class="map-subtitle">通道优先，再逐行排列</div>${vector(data.flat,true)}</div>`;
    const ch=Math.floor(state.flat/4),r=Math.floor((state.flat%4)/2),c=state.flat%2;
    $('window-note').textContent=`向量第 ${state.flat+1} 个元素 = ${num(data.flat[state.flat])}，来自通道 ${ch+1}、第 ${r+1} 行、第 ${c+1} 列。`;
  }else if(state.step===8){
    html=`<div class="dense-view"><div class="map-block"><div class="map-title">输入特征 x</div><div class="map-subtitle">12 维</div>${vector(data.flat,true)}</div><div class="operator"><span class="op-badge">Wx + b</span><span class="op-text">每个单元使用全部 12 个输入</span><span class="op-badge">ReLU</span></div><div class="map-block"><div class="map-title">隐藏表示 h</div><div class="map-subtitle">6 个全连接单元</div><div class="dense-nodes">${data.hidden.map((v,i)=>`<button class="dense-node ${state.unit===i?'selected':''}" data-unit="${i}"><small>单元 ${i+1}</small><strong>${num(v)}</strong></button>`).join('')}</div></div></div>`;
    $('window-note').textContent=`选中隐藏单元 ${state.unit+1}：净输入 n = ${num(data.n[state.unit])}，ReLU 输出 h = ${num(data.hidden[state.unit])}。`;
  }else{
    const best=data.probabilities.indexOf(Math.max(...data.probabilities));
    html=`<div class="output-layout"><div class="logit-table"><h3>全连接得分 z</h3>${labels.map((l,i)=>`<div class="${i===state.category?'chosen':''}"><span>${l}</span><span>${num(data.logits[i])}</span></div>`).join('')}<p class="map-caption">4 × 6 权重矩阵<br>加 4 个偏置</p></div><div><div class="map-title">Softmax 分类输出</div><div class="map-subtitle">点击一个类别，查看它的计算</div><div class="outputs">${labels.map((l,i)=>`<button class="output-row ${state.category===i?'selected':''} ${i===best?'top':''}" data-category="${i}" aria-label="${l}，输出 ${(data.probabilities[i]*100).toFixed(1)}%"><span>${l}</span><span class="bar-track"><span class="bar-fill" style="width:${data.probabilities[i]*100}%"></span></span><strong>${(data.probabilities[i]*100).toFixed(1)}%</strong></button>`).join('')}</div><div class="output-tag">当前最大输出：${labels[best]} · 未训练的教学参数</div></div></div>`;
    $('window-note').textContent=`归一化输出之和 = ${data.probabilities.reduce((s,v)=>s+v,0).toFixed(4)}。点击“对照第 61 页课件原图”，查看相同的分类流程。`;
  }
  $('visual').innerHTML=html;
  $('interaction-tip').textContent=isMap()?'点击输出格子可移动当前窗口；“扫描窗口”逐位置演示，“自动讲解”逐层切换。':state.step===7?'点击向量或原特征图中的元素，检查展平顺序。':state.step===8?'点击右侧全连接单元，检查加权求和。':state.step===9?'这些输出由当前固定参数计算得到，不是对图案的真实识别准确率。':'切换输入图案后，所有中间特征图都会重新计算。';
}
function renderCalc(){
  const s=steps[state.step];let html='';
  $('calc-title').textContent=isConv()?'通道贡献与最终求和':isPool()?'当前池化窗口':state.step===7?'向量元素的来源':state.step>=8?'选中单元的计算':'当前位置的计算';
  if(state.step===0){html=`<div class="calc-text">X 的形状：<strong>14 × 14 × 1</strong><div class="calc-line">元素总数：14 × 14 × 1 = 196</div><div class="muted">全部运算使用这张数值网格作为输入。</div></div>`;}
  else if(isConv()){
    const X=data[s.input],K=(state.step===1?C.kernels1:C.kernels2)[state.out],b=(state.step===1?C.biases1:C.biases2)[state.out];
    const sums=X.map((map,ch)=>K[ch].reduce((sum,row,u)=>sum+row.reduce((ss,w,v)=>ss+w*map[state.r+u][state.c+v],0),0));
    const ch=state.input,terms=K[ch].flatMap((row,u)=>row.map((w,v)=>`(${num(X[ch][state.r+u][state.c+v])} × ${num(w)})`));
    html=`<div class="calc-text"><div>显示的输入通道 ${ch+1}：</div><div class="calc-line">${terms.join(' + ')}</div><div class="calc-line">= <strong>${num(sums[ch])}</strong></div><div class="calc-sum">${sums.map((sum,i)=>`通道 ${i+1} 贡献：${num(sum)}`).join('<br>')}<br>偏置 b：${num(b)}</div><div>最终输出 = ${sums.map(v=>'('+num(v)+')').join(' + ')} + (${num(b)})</div><div>= <strong>${num(outputMap()[state.r][state.c])}</strong></div></div>`;
  }else if(isPool()){
    const w=getWindow(),X=data[s.input][state.out],vals=[X[w.r][w.c],X[w.r][w.c+1],X[w.r+1][w.c],X[w.r+1][w.c+1]];
    html=`<div class="calc-text">窗口中的四个数：<div class="calc-sum">${vals.slice(0,2).map(num).join('　')}<br>${vals.slice(2).map(num).join('　')}</div>max(${vals.map(num).join(', ')})<br>= <strong>${num(Math.max(...vals))}</strong></div>`;
  }else if(state.step===2||state.step===5){const v=data[s.input][state.out][state.r][state.c];html=`<div class="calc-text">输入值：${num(v)}<br>ReLU(${num(v)}) = max(0, ${num(v)})<br>= <strong>${num(Math.max(0,v))}</strong><div class="calc-sum">${v<0?'负响应被置为 0。':v>0?'正响应保持不变。':'零值保持为 0。'}</div></div>`;}
  else if(state.step===7){const ch=Math.floor(state.flat/4),r=Math.floor(state.flat%4/2),c=state.flat%2;html=`<div class="calc-text">通道 ${ch+1} → 第 ${r+1} 行 → 第 ${c+1} 列<div class="calc-sum">索引（从 0 开始）：<br>c × (H × W) + r × W + j<br>= ${ch} × 4 + ${r} × 2 + ${c}<br>= ${state.flat}</div>第 ${state.flat+1} 个向量元素：<strong>${num(data.flat[state.flat])}</strong></div>`;}
  else if(state.step===8){const i=state.unit;html=`<div class="calc-text">单元 ${i+1}：<div class="calc-line">n = ${C.denseW1[i].map((w,j)=>`(${num(w)} × ${num(data.flat[j])})`).join(' + ')} + (${num(C.denseB1[i])})</div><div class="calc-sum">n = <strong>${num(data.n[i])}</strong><br>h = max(0,n) = <strong>${num(data.hidden[i])}</strong></div></div>`;}
  else{const i=state.category,top=Math.max(...data.logits),sum=data.logits.reduce((v,z)=>v+Math.exp(z-top),0);html=`<div class="calc-text">${labels[i]}类别的全连接得分：<div class="calc-line">z = ${C.denseW2[i].map((w,j)=>`(${num(w)} × ${num(data.hidden[j])})`).join(' + ')} + (${num(C.denseB2[i])})</div><div class="calc-sum">z = <strong>${num(data.logits[i])}</strong></div>Softmax = exp(z − z<sub>max</sub>) / Σ exp(z<sub>j</sub> − z<sub>max</sub>)<br>= ${num(Math.exp(data.logits[i]-top))} / ${num(sum)}<br>= <strong>${(data.probabilities[i]*100).toFixed(2)}%</strong><div class="muted">减去最大得分可提高数值稳定性，不改变归一化结果。</div></div>`;}
  $('calc-body').innerHTML=html;
}
function renderControls(){
  $('prev').disabled=state.step===0;$('next').disabled=state.step===9;
  $('play').textContent=state.playing?'暂停讲解':state.step===9?'重新讲解':'自动讲解';
  $('scan').disabled=$('move').disabled=!isMap();$('scan').textContent=state.scanning?'暂停扫描':'扫描窗口';
}
function renderTools(){
  const count=state.step<=6?data[steps[state.step].output].length:1;
  $('output-channel-label').hidden=state.step===0||state.step>=7;
  $('input-channel-label').hidden=!isConv()||state.step===1;
  $('output-channel').innerHTML=Array.from({length:count},(_,i)=>`<option value="${i}" ${i===state.out?'selected':''}>通道 ${i+1}</option>`).join('');
  const inputCount=isConv()?data[steps[state.step].input].length:1;
  $('input-channel').innerHTML=Array.from({length:inputCount},(_,i)=>`<option value="${i}" ${i===state.input?'selected':''}>通道 ${i+1}</option>`).join('');
}
function render(){
  const s=steps[state.step];
  $('steps').innerHTML=steps.map((s,i)=>`<button data-step="${i}" class="${i===state.step?'active':i<state.step?'done':''}" ${i===state.step?'aria-current="step"':''}><span>${String(i+1).padStart(2,'0')} · ${s.sub}</span>${s.short}</button>`).join('');
  $('step-kicker').textContent=state.step<=6?'特征提取':state.step===7?'连接特征与分类':'分类';
  $('step-title').textContent=s.title;$('counter').textContent=`步骤 ${state.step+1} / 10`;$('phase').textContent=state.step<=6?'特征提取':'分类准备与输出';
  $('explain-title').textContent=s.heading;$('explain-text').textContent=s.text;$('formula').innerHTML=s.formula;$('teaching-note').textContent=s.note;
  $('input-shape').textContent=shapeText(data[s.input]);$('output-shape').textContent=shapeText(data[s.output]);
  $('shape-badge').textContent=shapeText(data[s.input])+' → '+shapeText(data[s.output]);
  $('parameter-count').textContent=s.params;$('information').textContent=s.info;
  $('params-summary').textContent='教学网络共 183 个参数；形状采用 H × W × C';
  renderTools();renderControls();renderVisual();renderCalc();
}
$('steps').addEventListener('click',e=>{const b=e.target.closest('[data-step]');if(b)selectStep(Number(b.dataset.step));});
$('prev').addEventListener('click',()=>selectStep(state.step-1));$('next').addEventListener('click',()=>selectStep(state.step+1));
$('play').addEventListener('click',togglePlay);$('scan').addEventListener('click',toggleScan);
$('move').addEventListener('click',()=>{stop();advanceWindow();});
$('pattern').addEventListener('change',()=>{stop();state.pattern=$('pattern').value;data=C.run(state.pattern);chooseInteresting();render();});
$('output-channel').addEventListener('change',()=>{stop();state.out=Number($('output-channel').value);chooseInteresting();renderVisual();renderCalc();renderControls();});
$('input-channel').addEventListener('change',()=>{state.input=Number($('input-channel').value);renderVisual();renderCalc();});
$('numbers').addEventListener('change',renderVisual);
$('speed').addEventListener('change',()=>{if(state.playing){clearTimeout(lectureTimer);lectureTimer=setTimeout(layerTick,timing('layer'));}if(state.scanning){clearTimeout(scanTimer);scanTimer=setTimeout(scanTick,timing('scan'));}});
$('visual').addEventListener('click',e=>{
  const cell=e.target.closest('[data-cell-role]'),flat=e.target.closest('[data-flat]'),unit=e.target.closest('[data-unit]'),category=e.target.closest('[data-category]');
  if(cell){const r=Number(cell.dataset.r),c=Number(cell.dataset.c),role=cell.dataset.cellRole;
    if(role==='output'){stop();state.r=r;state.c=c;}
    else if(role==='input'&&isMap()){stop();const map=outputMap(),stride=isPool()?2:1;state.r=Math.min(map.length-1,Math.floor(r/stride));state.c=Math.min(map[0].length-1,Math.floor(c/stride));}
    else if(role==='flat-input')state.flat=Number(cell.dataset.channel)*4+r*2+c;
    else if(role==='raw'){$('window-note').textContent=`输入第 ${r+1} 行、第 ${c+1} 列 = ${num(data.x[0][r][c])}。`;return;}
  }
  if(flat&&state.step===7)state.flat=Number(flat.dataset.flat);
  if(unit)state.unit=Number(unit.dataset.unit);
  if(category)state.category=Number(category.dataset.category);
  if(cell||flat||unit||category){renderVisual();renderCalc();renderControls();}
});
$('lecture').addEventListener('click',()=>{const enabled=!document.body.classList.contains('lecture-mode');document.body.classList.toggle('lecture-mode',enabled);$('lecture').textContent=enabled?'退出课堂':'课堂模式';});
document.addEventListener('keydown',e=>{if(e.target.closest('input,select,button,summary'))return;if(e.key===' '){e.preventDefault();togglePlay();}if(e.key==='ArrowRight'){e.preventDefault();selectStep(state.step+1);}if(e.key==='ArrowLeft'){e.preventDefault();selectStep(state.step-1);}});
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();renderControls();}});
render();
