// Central differences check every weight/bias for all offered nonlinearities.
const assert=require('node:assert/strict');
const N=require('./dist/model.js');
let checked=0;
for(const type of ['sigmoid','tanh','relu']){
  const p=N.initial(),input=[.6,-.4],target=[.8],r=N.evaluate(p,input,target,type),h=1e-6;
  for(const key of ['W','b'])for(let m=0;m<p[key].length;m++){
    const entries=key==='W'?p.W[m].flatMap((row,i)=>row.map((_,j)=>[i,j])):p.b[m].map((_,i)=>[i]);
    for(const [i,j] of entries){
      const plus=N.clone(p),minus=N.clone(p);
      if(key==='W'){plus.W[m][i][j]+=h;minus.W[m][i][j]-=h;}else{plus.b[m][i]+=h;minus.b[m][i]-=h;}
      const numerical=(N.forward(plus,input,target,type).loss-N.forward(minus,input,target,type).loss)/(2*h);
      const analytic=key==='W'?r.dW[m][i][j]:r.db[m][i];
      assert.ok(Math.abs(numerical-analytic)<1e-6,`${type} ${key}[${m}][${i}][${j}]: ${numerical} vs ${analytic}`);checked++;
    }
  }
  assert.ok(N.forward(N.update(p,r,.1),input,target,type).loss<r.loss,`${type}: first update should reduce this example's loss`);
  const before=JSON.stringify(p);N.update(p,r,.1);assert.equal(JSON.stringify(p),before,'Computing an update must not mutate the forward-pass parameters');
}
console.log(`Passed ${checked} finite-difference gradients, loss-reduction and immutable-update checks.`);
