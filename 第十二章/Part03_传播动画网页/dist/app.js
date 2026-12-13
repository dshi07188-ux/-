/* All displayed activations, sensitivities and gradients come from model.js. */
'use strict';
const N = window.NetworkModel;
const $ = id => document.getElementById(id);
const sub = n => String(n).replace(/[0-9]/g, x => '₀₁₂₃₄₅₆₇₈₉'[x]);
const supers = n => '⁽' + String(n).replace(/[0-9]/g, x => '⁰¹²³⁴⁵⁶⁷⁸⁹'[x]) + '⁾';
const f = x => !Number.isFinite(x) ? '溢出' : Math.abs(x) > 9999 || (Math.abs(x) > 0 && Math.abs(x) < .0001) ? x.toExponential(2) : (Math.abs(x) < .00005 ? 0 : x).toFixed(4);
const sign = x => x < 0 ? '−' + f(-x) : f(x);
const actNames = {sigmoid:'Sigmoid',tanh:'Tanh',relu:'ReLU'};
const stages = [
  ['准备输入','把输入送入网络','输入向量 p 是前向传播的起点。权重和偏置决定每个神经元如何组合上一层的信息。','a<sup>(0)</sup> = p','先观察输入层。此时网络尚未产生预测，也还没有反向传播梯度。'],
  ['前向传播 · 第 1 层','加权求和，再做非线性变换','第一个隐藏层把两个输入分别加权，加入偏置，再通过激活函数。把净输入 n 和输出 a 都保存下来。','n<sup>(1)</sup> = W<sup>(1)</sup>p + b<sup>(1)</sup><span class="math-row">a<sup>(1)</sup> = f(n<sup>(1)</sup>)</span>','点击一个神经元，检查它的加权求和。偏置在激活函数之前加入。'],
  ['前向传播 · 第 2 层','让表示继续向前流动','第二个隐藏层接收上一层的三个激活值。上一层的输出，成为这一层的输入。','n<sup>(2)</sup> = W<sup>(2)</sup>a<sup>(1)</sup> + b<sup>(2)</sup><span class="math-row">a<sup>(2)</sup> = f(n<sup>(2)</sup>)</span>','每一层都复用同一结构：仿射变换，再接非线性激活。'],
  ['前向传播 · 输出层','网络给出一次预测','输出层使用线性激活，因此输出等于净输入。这个示例对应一个标量回归任务。','a<sup>(3)</sup> = n<sup>(3)</sup><span class="math-row">= W<sup>(3)</sup>a<sup>(2)</sup> + b<sup>(3)</sup></span>','隐藏层提供非线性表达能力；输出层激活函数则根据任务选择。'],
  ['计算损失','预测离目标还有多远？','用预测与目标之间的平方误差衡量本次预测。损失是后续反向传播的起点。','J = (a<sup>(3)</sup> − t)<sup>2</sup>','与课件保持一致，平方误差没有乘 1/2，因此后续输出层导数保留系数 2。'],
  ['反向传播 · 输出层','先计算输出层敏感度','敏感度 s 表示损失对净输入 n 的偏导数。输出层是线性函数，局部导数为 1。','s<sup>(3)</sup> = ∂J / ∂n<sup>(3)</sup><span class="math-row">= 2(a<sup>(3)</sup> − t) × 1</span>','反向传递的是损失的梯度。这里不是把误差再次作为数据送入网络。'],
  ['反向传播 · 第 2 层','沿着连接，汇总下游影响','将下一层敏感度乘以下一层权重的转置，再逐元素乘以本层激活函数导数。','s<sup>(2)</sup> = F<sup>(2)</sup>(W<sup>(3)</sup>)<sup>T</sup>s<sup>(3)</sup>','F 是激活函数导数组成的对角矩阵。转置权重把下一层的影响汇总到本层。'],
  ['反向传播 · 第 1 层','把链式法则继续向前展开','一个隐藏单元可能影响多个下一层单元。先把这些路径的贡献相加，再乘以本单元的局部导数。','s<sup>(1)</sup> = F<sup>(1)</sup>(W<sup>(2)</sup>)<sup>T</sup>s<sup>(2)</sup>','点击某条连接线，可以看到参数梯度中的局部导数来自前向传播保存的激活值。'],
  ['计算全部参数梯度','把敏感度与输入组合起来','本层敏感度与前一层激活值作外积，得到整个权重矩阵的梯度。偏置的梯度就等于敏感度。','∇<sub>W⁽ᵐ⁾</sub>J = s<sup>(m)</sup>(a<sup>(m−1)</sup>)<sup>T</sup><span class="math-row">∇<sub>b⁽ᵐ⁾</sub>J = s<sup>(m)</sup></span>','到这里仍没有修改任何权重。三层梯度都由本轮同一组前向缓存计算得到。'],
  ['统一更新参数','沿负梯度方向，完成一次学习','现在统一更新所有权重和偏置。绿色表示更新完成；图中数值是用更新后的参数重新前向计算得到的结果。','W<sup>(m)</sup> ← W<sup>(m)</sup> − μ∇<sub>W⁽ᵐ⁾</sub>J<span class="math-row">b<sup>(m)</sup> ← b<sup>(m)</sup> − μs<sup>(m)</sup>','梯度来自更新前的缓存。更新后额外做一次前向计算，用于比较损失；点击“计算下一轮”继续学习。']
];
let params = N.initial(), step = 0, rounds = 0, playing = false, timer = null;
let input = [.6,-.4], target = [.8], rate = .1, activation = 'sigmoid';
let result, nextParams, nextResult, history = [], selected = {kind:'node',l:0,i:0};
const sizes = [2,3,2,1], xs = [105,335,565,795], ys = [[156,290],[93,223,353],[156,290],[223]];
const phase = () => step < 5 ? 'forward' : step < 8 ? 'back' : 'update';
function compute() {
  result = N.evaluate(params,input,target,activation);
  nextParams = N.update(params,result,rate);
  nextResult = N.forward(nextParams,input,target,activation);
}
function stop() { playing = false; clearTimeout(timer); timer = null; }
function setSelectionForStep() {
  const l = step === 0 ? 0 : step < 4 ? step : step < 6 ? 3 : step === 6 ? 2 : 1;
  selected = {kind:'node',l,i:0};
}
function go(value) { stop(); step = Math.max(0,Math.min(9,value)); setSelectionForStep(); render(); }
function tick() {
  if (!playing) return;
  if (step === 9) { stop(); renderPlayback(); return; }
  step++; setSelectionForStep(); render();
  if (step === 9) { stop(); renderPlayback(); }
  else timer = setTimeout(tick,Number($('speed').value));
}
function start() {
  if (step === 9) advanceRound(false);
  playing = true; renderPlayback(); renderNetwork();
  timer = setTimeout(tick,Number($('speed').value));
}
function advanceRound(autoplay = false) {
  stop();
  if (!Number.isFinite(nextResult.loss)) { $('teaching-note').textContent='本次更新发生数值溢出。请减小学习率，或重置实验。'; return; }
  params = N.clone(nextParams); rounds++;
  history.push(nextResult.loss); compute(); step=0; setSelectionForStep(); render();
  if (autoplay) start();
}
function restart(all = true) {
  stop(); if (all) {params=N.initial();rounds=0;} step=0; compute();
  if(all) history=[result.loss];
  setSelectionForStep(); render();
}
function valueForNode(l,i) {
  if(l===0) return input[i];
  if(step===9) return nextResult.a[l][i];
  return step>=l ? result.a[l][i] : null;
}
function sensitivityVisible(l) { return l>0 && step>=8-l && step<=8; }
function edgePath(l,i,j) {
  const x1=xs[l-1]+34,y1=ys[l-1][j],x2=xs[l]-34,y2=ys[l][i];
  return `M${x1} ${y1} C${x1+66} ${y1},${x2-66} ${y2},${x2} ${y2}`;
}
function renderNetwork() {
  let html='<title>2–3–2–1 神经网络：蓝色信号向前，红色梯度向后，绿色表示参数已更新</title>';
  for(let l=1;l<4;l++) {
    let active=step===l?'active-forward':step===8-l&&step>=5?'active-back':step>=8?'active-update':'';
    html+=`<rect class="network-layer ${active}" x="${xs[l]-87}" y="58" width="174" height="340" rx="18"/>`;
  }
  for(let l=1;l<4;l++)for(let i=0;i<sizes[l];i++)for(let j=0;j<sizes[l-1];j++){
    const active=step===l || (step>=5&&step<=7&&(l===8-step||l===9-step));
    const back=phase()==='back', isSelected=selected.kind==='edge'&&selected.l===l&&selected.i===i&&selected.j===j;
    const cls=`edge ${active?'active':''} ${active&&back?'back':''} ${step===9?'updated':''} ${isSelected?'selected':''}`;
    const p=edgePath(l,i,j), data=`data-kind="edge" data-l="${l}" data-i="${i}" data-j="${j}"`;
    const w=(step===9?nextParams:params).W[l-1][i][j];
    html+=`<path class="${cls}" d="${p}"/><path class="edge-hit" d="${p}" ${data} tabindex="0" role="button" aria-label="第 ${l} 层权重 w${i+1},${j+1}，${f(w)}"><title>W${supers(l)}[${i+1}, ${j+1}] = ${f(w)} · 点击检查梯度</title></path>`;
    if(active && !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
      html+=`<circle class="packet ${back?'back':''}" r="3.8" opacity=".95"><animateMotion dur="${Number($('speed').value)/1700}s" repeatCount="indefinite" path="${p}" keyPoints="${back?'1;0':'0;1'}" keyTimes="0;1" calcMode="linear"/></circle>`;
  }
  for(let l=0;l<4;l++) {
    const title=l===0?'输入层':l===3?'输出层':`隐藏层 ${l}`;
    html+=`<text x="${xs[l]}" y="23" text-anchor="middle" class="layer-title">${title}</text><text x="${xs[l]}" y="46" text-anchor="middle" class="layer-dim">${sizes[l]} × 1${l>0&&l<3?' · '+actNames[activation]:l===3?' · 线性':''}</text>`;
    if(l>0)html+=`<text class="weight-label" x="${xs[l]-112}" y="430" text-anchor="middle">W${supers(l)}：${sizes[l]} × ${sizes[l-1]}</text>`;
    for(let i=0;i<sizes[l];i++){
      const selectedNode=selected.kind==='node'&&selected.l===l&&selected.i===i;
      const nodePhase=step===9&&l>0?'updated':sensitivityVisible(l)?'back':(step>=l&&l>0?'forward':'');
      const val=valueForNode(l,i), name=l===0?'p'+sub(i+1):'a'+sub(i+1)+supers(l);
      const show=$('show-values').checked&&val!==null;
      const compactValue=val!==null&&Math.abs(val)<100?val.toFixed(3):f(val);
      html+=`<g class="node ${l===0?'input':''} ${nodePhase} ${selectedNode?'selected':''}" data-kind="node" data-l="${l}" data-i="${i}" tabindex="0" role="button" aria-label="${name}${val!==null?'，值为 '+f(val):'，尚未计算'}"><circle cx="${xs[l]}" cy="${ys[l][i]}" r="34"/><text class="${show?'node-value':'node-symbol'}" x="${xs[l]}" y="${ys[l][i]+6}" text-anchor="middle">${show?compactValue:name}</text><text class="node-sub" text-anchor="middle" x="${xs[l]}" y="${ys[l][i]+57}">${show?name:val!==null?'已计算':'待计算'}</text>`;
      if(sensitivityVisible(l))html+=`<text class="sensitivity" text-anchor="middle" x="${xs[l]}" y="${ys[l][i]-47}">s = ${f(result.s[l-1][i])}</text>`;
      html+='</g>';
    }
  }
  $('network').innerHTML=html;
  try {if(!playing)$('network').pauseAnimations();else $('network').unpauseAnimations();} catch{}
  document.body.classList.toggle('paused',!playing);
}
function layerVector(v) {return '['+v.map(f).join(', ')+']';}
function renderExplanation() {
  const s=stages[step], ph=phase();
  $('stage-title').textContent=s[0];$('step-counter').textContent=`步骤 ${String(step+1).padStart(2,'0')} / 10`;
  $('type-badge').textContent=ph==='forward'?'前向传播':ph==='back'?'反向传播':'参数更新';
  $('type-badge').className='type-badge '+(ph==='forward'?'':ph);
  $('explain-title').textContent=s[1];$('stage-description').textContent=s[2];
  $('stage-formula').innerHTML=s[3];$('stage-formula').className='formula '+(ph==='forward'?'':ph);
  $('teaching-note').textContent=s[4];
  const direction=ph==='forward'?step===4?'比较预测与目标':'信号从左向右传播':ph==='back'?'梯度从右向左传播':step===8?'敏感度 × 前一层激活值':'全层参数统一更新';
  $('direction-label').textContent=direction;$('direction-label').style.color=ph==='back'?'var(--orange)':ph==='update'?'var(--green)':'var(--blue)';
  $('direction-description').textContent=step===9?'当前节点显示更新后的前向计算结果。':'点击节点或连接线，查看它的计算。';
  let example='';
  if(step===0)example=`p = ${layerVector(input)}`;
  if(step>0&&step<4)example=`n${supers(step)} = ${layerVector(result.n[step-1])}<br><strong>a${supers(step)} = ${layerVector(result.a[step])}</strong>`;
  if(step===4)example=`(${f(result.a[3][0])} − ${f(target[0])})² = <strong>${f(result.loss)}</strong>`;
  if(step>=5&&step<=7){const l=8-step;example=`s${supers(l)} = <strong>${layerVector(result.s[l-1])}</strong><br>f′${supers(l)} = ${layerVector(result.df[l-1])}`;}
  if(step===8)example='以第 1 层 w₁,₁ 为例：<br>'+`${f(result.s[0][0])} × ${f(input[0])} = <strong>${f(result.dW[0][0][0])}</strong>`;
  if(step===9)example=`μ = ${f(rate)}<br>J：${f(result.loss)} 变为 <strong>${f(nextResult.loss)}</strong>`;
  $('numerical-example').innerHTML=example;
  renderInspector();
}
function renderInspector() {
  const {l,i,j,kind}=selected;
  if(kind==='node'&&l===0){$('inspect-title').textContent=`输入 p${sub(i+1)}`;$('inspect-body').innerHTML=`<div class="detail-title">p${sub(i+1)} = ${f(input[i])}</div><div class="calc-row">这是原始输入，也是第一层权重梯度中的局部因子。</div>`;return;}
  const m=l-1, shown=step===9?nextResult:result, shownP=step===9?nextParams:params;
  if(kind==='edge'){
    $('inspect-title').textContent=`权重 w${sub(i+1)+sub(j+1)}${supers(l)}`;
    let html=`<div class="detail-title">连接：a${sub(j+1)}${supers(l-1)} 到第 ${l} 层单元 ${i+1}</div><div class="calc-row">w = <strong>${f(shownP.W[m][i][j])}</strong></div>`;
    if(step>=8)html+=`<div class="calc-row">∂J/∂w = s × a</div><div class="calc-row">= ${f(result.s[m][i])} × ${f(result.a[m][j])}</div><div class="calc-row">= <strong>${f(result.dW[m][i][j])}</strong></div>`;
    else html+='<div class="detail-empty">到“计算全部参数梯度”步骤后，查看这条连接的梯度分解。</div>';
    if(step===9)html+=`<div class="calc-row">更新：${f(params.W[m][i][j])} − ${f(rate)} × ${f(result.dW[m][i][j])}</div><div class="calc-row">= <strong>${f(nextParams.W[m][i][j])}</strong></div>`;
    $('inspect-body').innerHTML=html;return;
  }
  $('inspect-title').textContent=`第 ${l} 层 · 单元 ${i+1}`;
  if(step<l){$('inspect-body').innerHTML='<div class="detail-empty">这一层尚未进行前向计算。点击“下一步”，观察信号抵达这里。</div>';return;}
  const terms=shownP.W[m][i].map((w,k)=>`(${sign(w)} × ${sign(shown.a[m][k])})`).join(' + ');
  let html=`<div class="calc-row">n = ${terms} + (${sign(shownP.b[m][i])})</div><div class="calc-row">n = <strong>${f(shown.n[m][i])}</strong></div><div class="calc-row">a = ${l===3?'n':actNames[activation]+'(n)'} = <strong>${f(shown.a[l][i])}</strong></div>`;
  if(sensitivityVisible(l)){
    html+=`<div class="value-pair"><div><span>局部导数 f′(n)</span><strong>${f(result.df[m][i])}</strong></div><div><span>敏感度 s</span><strong>${f(result.s[m][i])}</strong></div></div>`;
    if(l<3){const summed=params.W[m+1].reduce((v,row,k)=>v+row[i]*result.s[m+1][k],0);html+=`<div class="calc-row">s = f′(n) × Σₖ wₖ,ᵢ sₖ</div><div class="calc-row">= ${f(result.df[m][i])} × (${f(summed)})</div>`;}
  }
  if(step===9)html+=`<div class="calc-row">偏置：${f(params.b[m][i])} 变为 <strong>${f(nextParams.b[m][i])}</strong></div>`;
  $('inspect-body').innerHTML=html;
}
function renderPlayback() {
  $('play-label').textContent=playing?'暂停动画':step===9?'播放下一轮':'播放全过程';
  $('play-icon').textContent=playing?'Ⅱ':'▶';$('play').setAttribute('aria-label',playing?'暂停传播动画':'播放传播动画');
  $('previous').disabled=step===0;$('next').textContent=step===9?'进入下一轮':'下一步';
  document.body.classList.toggle('paused',!playing);
  try {if(playing)$('network').unpauseAnimations();else $('network').pauseAnimations();} catch{}
}
function matrixHTML(values,cls='') {
  const rows=Array.isArray(values[0])?values:[values];
  return `<div class="matrix ${cls}" style="grid-template-columns:repeat(${rows[0].length},minmax(0,1fr))">${rows.flat().map(v=>'<span>'+f(v)+'</span>').join('')}</div>`;
}
function renderParameters(){
  const p=step===9?nextParams:params;
  $('parameter-tables').innerHTML=p.W.map((W,m)=>`<div class="matrix-group"><h3>第 ${m+1} 层 · ${W.length} × ${W[0].length}</h3><div class="matrix-label">W${supers(m+1)}${step===9?'（更新后）':''}</div>${matrixHTML(W,step===9?'next':'')}<div class="matrix-label">b${supers(m+1)}</div>${matrixHTML(p.b[m],step===9?'next':'')}${step>=8?`<div class="matrix-label">∇W J（由更新前参数计算）</div>${matrixHTML(result.dW[m],'grad')}<div class="matrix-label">∇b J = s</div>${matrixHTML(result.db[m],'grad')}`:'<p class="small-label">到步骤 9 查看梯度矩阵。</p>'}</div>`).join('');
}
function renderChart(){
  const vals=step===9?[...history,nextResult.loss]:history.slice(), finite=vals.filter(Number.isFinite);
  const display=finite.slice(-50), ymax=Math.max(.000001,...display)*1.15;
  const left=53,right=425,top=12,bottom=135;
  const x=i=>left+(display.length===1?0:i/(display.length-1))*(right-left),y=v=>bottom-v/ymax*(bottom-top);
  let svg='<title>平方误差随参数更新次数变化</title>';
  for(let i=0;i<3;i++){const v=ymax*i/2,yy=y(v);svg+=`<path class="chart-grid" d="M${left} ${yy}H${right}"/><text class="chart-axis" x="${left-8}" y="${yy+4}" text-anchor="end">${v<.01?v.toExponential(1):v.toFixed(3)}</text>`;}
  if(display.length>1)svg+=`<path d="M${display.map((v,i)=>`${x(i)},${y(v)}`).join(' L')}" fill="none" stroke="var(--green)" stroke-width="2.7" stroke-linejoin="round"/>`;
  display.forEach((v,i)=>{svg+=`<circle cx="${x(i)}" cy="${y(v)}" r="${i===display.length-1?4.5:2.5}" fill="var(--green)"><title>更新 ${Math.max(0,finite.length-display.length)+i} 次：J = ${f(v)}</title></circle>`;});
  svg+=`<text class="chart-axis" x="${left}" y="160">第 ${Math.max(0,finite.length-display.length)} 次</text><text class="chart-axis" x="${right}" y="160" text-anchor="end">第 ${Math.max(0,finite.length-1)} 次更新</text>`;
  $('loss-chart').innerHTML=svg;
  if(step===9){const change=nextResult.loss-result.loss,pct=result.loss>1e-14?Math.abs(change)/result.loss*100:0;$('loss-trend').textContent=change<=0?`下降 ${pct.toFixed(1)}%`:`上升 ${pct.toFixed(1)}%`;$('loss-trend').className='loss-trend'+(change>0?' increase':'');$('loss-caption').textContent=change<=0?'这次更新使损失下降。可以进入下一轮，观察学习过程。':'这次更新使损失上升。学习率可能过大，试着调小 μ 再比较。';}
  else{$('loss-trend').textContent=rounds?'已记录 '+rounds+' 次更新':'等待第一次更新';$('loss-trend').className='loss-trend';$('loss-caption').textContent='完成最后一步后，在曲线上比较更新前后的损失。';}
}
function render(){
  renderNetwork();renderExplanation();renderPlayback();renderParameters();renderChart();
  $('metric-target').textContent=f(target[0]);$('metric-prediction').textContent=step>=3?f((step===9?nextResult:result).a[3][0]):'—';$('metric-loss').textContent=step>=4?f(step===9?nextResult.loss:result.loss):'—';$('metric-epoch').innerHTML=`${rounds+(step===9?1:0)} <small>次</small>`;
  document.querySelectorAll('[data-jump]').forEach(b=>{const j=Number(b.dataset.jump);b.classList.toggle('active',j===0?step<5:j===5?step>=5&&step<8:step>=8);});
  $('timeline').innerHTML=stages.map((s,i)=>`<button data-step="${i}" class="${i<step?'done':i===step?'current':''} ${i>=5&&i<=7?'back':i>=8?'update':''}" title="${i+1}. ${s[0]}" aria-label="步骤 ${i+1}：${s[0]}" ${i===step?'aria-current="step"':''}></button>`).join('');
  $('p1-value').textContent=f(input[0]);$('p2-value').textContent=f(input[1]);$('target-value').textContent=f(target[0]);$('rate-value').textContent=f(rate);
  $('next-round').textContent=step===9?'进入下一轮':'完成本轮计算';
}
$('play').addEventListener('click',()=>{if(playing){stop();renderPlayback();}else start();});
$('previous').addEventListener('click',()=>go(step-1));
$('next').addEventListener('click',()=>step===9?advanceRound():go(step+1));
$('reset').addEventListener('click',()=>{input=[.6,-.4];target=[.8];rate=.1;activation='sigmoid';$('p1').value=.6;$('p2').value=-.4;$('target').value=.8;$('rate').value=.1;$('activation').value='sigmoid';restart();});
$('next-round').addEventListener('click',()=>step===9?advanceRound(true):go(9));
$('speed').addEventListener('change',()=>{if(playing){clearTimeout(timer);timer=setTimeout(tick,Number($('speed').value));}renderNetwork();});
$('show-values').addEventListener('change',renderNetwork);
document.querySelectorAll('[data-jump]').forEach(b=>b.addEventListener('click',()=>go(Number(b.dataset.jump))));
$('timeline').addEventListener('click',e=>{const b=e.target.closest('[data-step]');if(b)go(Number(b.dataset.step));});
function selectNetwork(e){const g=e.target.closest('[data-kind]');if(!g)return;selected={kind:g.dataset.kind,l:Number(g.dataset.l),i:Number(g.dataset.i),j:Number(g.dataset.j)};renderNetwork();renderInspector();}
$('network').addEventListener('click',selectNetwork);
$('network').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectNetwork(e);}});
for(const id of ['p1','p2','target'])$(id).addEventListener('input',()=>{input=[Number($('p1').value),Number($('p2').value)];target=[Number($('target').value)];restart();});
$('rate').addEventListener('input',()=>{rate=Number($('rate').value);restart(false);});
$('activation').addEventListener('change',()=>{activation=$('activation').value;restart();});
function setLectureMode(enabled){document.body.classList.toggle('lecture-mode',enabled);$('fullscreen').textContent=enabled?'退出课堂':'课堂全屏';}
$('fullscreen').addEventListener('click',async()=>{
  if(document.body.classList.contains('lecture-mode')){setLectureMode(false);if(document.fullscreenElement)try{await document.exitFullscreen();}catch{}return;}
  setLectureMode(true);
  try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();}catch{/* Keep the focused classroom layout when fullscreen is unavailable. */}
});
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)setLectureMode(false);});
document.addEventListener('keydown',e=>{if(e.target.closest('input,select,button,summary,[data-kind]'))return;if(e.key===' '){e.preventDefault();$('play').click();}if(e.key==='ArrowRight'){e.preventDefault();$('next').click();}if(e.key==='ArrowLeft'){e.preventDefault();$('previous').click();}});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing){stop();renderPlayback();}});
compute();history=[result.loss];render();
