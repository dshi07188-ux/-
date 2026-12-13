(function(root){
  'use strict';
  const matrix=(h,w,fn)=>Array.from({length:h},(_,r)=>Array.from({length:w},(_,c)=>fn(r,c)));
  function input(pattern='boat'){
    const boat=['00000000000000','00000001000000','00000001100000','00000001110000','00000001111000','00000001111100','00000001111110','00000001000000','00111111111100','00011111111000','00001111110000','00000000000000','00100010001000','00000000000000'];
    return [matrix(14,14,(r,c)=>pattern==='vertical'?(c%4<2?1:0):pattern==='horizontal'?(r%4<2?1:0):pattern==='checker'?((Math.floor(r/2)+Math.floor(c/2))%2):Number(boat[r][c])*(r===12?.3:1))];
  }
  const kernels1=[[[[-1,0,1],[-1,0,1],[-1,0,1]]],[[[-1,-1,-1],[0,0,0],[1,1,1]]]];
  const kernels2=[
    [[[.1,.1,.1],[.1,.2,.1],[.1,.1,.1]],[[0,.25,0],[.25,.5,.25],[0,.25,0]]],
    [[[.25,0,-.25],[.5,0,-.5],[.25,0,-.25]],[[-.1,-.1,-.1],[0,0,0],[.1,.1,.1]]],
    [[[0,-.2,0],[-.2,1,-.2],[0,-.2,0]],[[.15,0,.15],[0,.3,0],[.15,0,.15]]]
  ];
  const biases1=[0,.05],biases2=[.05,0,-.05];
  const denseW1=matrix(6,12,(i,j)=>Math.round(Math.sin((i+1)*7+(j+1)*3)*30)/100);
  const denseB1=[.1,-.1,.05,.1,-.05,.05];
  const denseW2=matrix(4,6,(i,j)=>Math.round(Math.cos((i+1)*5+(j+1)*2)*35)/100);
  const denseB2=[0,-.1,.5,.05];
  function conv(X,K,b){
    const h=X[0].length-K[0][0].length+1,w=X[0][0].length-K[0][0][0].length+1;
    return K.map((filter,o)=>matrix(h,w,(r,c)=>filter.reduce((all,k,ch)=>all+k.reduce((rowSum,row,u)=>rowSum+row.reduce((s,v,vv)=>s+v*X[ch][r+u][c+vv],0),0),b[o])));
  }
  const relu=X=>X.map(ch=>ch.map(row=>row.map(v=>Math.max(0,v))));
  const pool=X=>X.map(ch=>matrix(Math.floor(ch.length/2),Math.floor(ch[0].length/2),(r,c)=>Math.max(ch[2*r][2*c],ch[2*r][2*c+1],ch[2*r+1][2*c],ch[2*r+1][2*c+1])));
  const flatten=X=>X.flat(2);
  const dense=(a,W,b)=>W.map((row,i)=>row.reduce((s,w,j)=>s+w*a[j],b[i]));
  function softmax(z){const top=Math.max(...z),e=z.map(v=>Math.exp(v-top)),sum=e.reduce((s,v)=>s+v,0);return e.map(v=>v/sum);}
  function run(pattern){const x=input(pattern),c1=conv(x,kernels1,biases1),a1=relu(c1),p1=pool(a1),c2=conv(p1,kernels2,biases2),a2=relu(c2),p2=pool(a2),flat=flatten(p2),n=dense(flat,denseW1,denseB1),hidden=n.map(v=>Math.max(0,v)),logits=dense(hidden,denseW2,denseB2);return{x,c1,a1,p1,c2,a2,p2,flat,n,hidden,logits,probabilities:softmax(logits)};}
  const shape=X=>[X[0].length,X[0][0].length,X.length];
  const api={matrix,input,kernels1,kernels2,biases1,biases2,denseW1,denseB1,denseW2,denseB2,conv,relu,pool,flatten,dense,softmax,run,shape};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.CNN=api;
})(typeof globalThis!=='undefined'?globalThis:this);
