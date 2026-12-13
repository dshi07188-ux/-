const assert=require('node:assert/strict');
const C=require('./dist/model.js');
// A direction-sensitive kernel catches accidental flipping of the kernel.
const X=[[[1,2,3],[4,5,6],[7,8,9]]],K=[[[[1,0,-1],[1,0,-1],[1,0,-1]]]];
assert.equal(C.conv(X,K,[.25])[0][0][0],-5.75);
const multichannel=C.conv([[[2]],[[3]]],[[[[4]],[[5]]]],[-1]);
assert.equal(multichannel[0][0][0],22,'Sum both input channels, then add bias once');
assert.deepEqual(C.pool([[[1,9,2,3],[4,5,8,7],[0,1,6,5],[2,3,4,9]]]),[[[9,8],[3,9]]]);
assert.deepEqual(C.relu([[[-1,0,2]]]),[[[0,0,2]]]);
assert.deepEqual(C.flatten([[[1,2],[3,4]],[[5,6],[7,8]]]),[1,2,3,4,5,6,7,8]);
for(const pattern of ['boat','vertical','horizontal','checker']){
  const d=C.run(pattern);
  for(const [key,shape] of Object.entries({x:[14,14,1],c1:[12,12,2],a1:[12,12,2],p1:[6,6,2],c2:[4,4,3],a2:[4,4,3],p2:[2,2,3]}))assert.deepEqual(C.shape(d[key]),shape,pattern+' '+key);
  assert.equal(d.flat.length,12);assert.equal(d.hidden.length,6);assert.equal(d.logits.length,4);
  assert.ok(d.probabilities.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
  assert.ok(Math.abs(d.probabilities.reduce((s,v)=>s+v,0)-1)<1e-12);
}
assert.ok(C.softmax([1000,1001,1002]).every(Number.isFinite),'Stable Softmax must not overflow');
const params=C.kernels1.flat(3).length+C.biases1.length+C.kernels2.flat(3).length+C.biases2.length+C.denseW1.flat().length+C.denseB1.length+C.denseW2.flat().length+C.denseB2.length;
assert.equal(params,183);
console.log('Passed convolution orientation, multi-channel bias, pooling, ReLU, flatten order, four input presets, all shapes, Softmax stability and parameter-count checks.');
