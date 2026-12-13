(function (root) {
  'use strict';
  const clone = x => JSON.parse(JSON.stringify(x));
  const initial = () => ({
    W: [[[.8, -.4], [-.3, .6], [.5, .7]], [[.4, -.5, .7], [-.6, .8, .2]], [[.9, -.7]]],
    b: [[.1, -.2, .05], [.05, -.1], [.1]]
  });
  function activation(x, type) {
    if (type === 'tanh') return Math.tanh(x);
    if (type === 'relu') return Math.max(0, x);
    return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
  }
  function derivative(n, a, type) {
    if (type === 'tanh') return 1 - a * a;
    if (type === 'relu') return n > 0 ? 1 : 0;
    return a * (1 - a);
  }
  function forward(params, input, target, type = 'sigmoid') {
    const a = [input.slice()], n = [];
    params.W.forEach((W, m) => {
      n[m] = W.map((row, i) => row.reduce((v, w, j) => v + w * a[m][j], params.b[m][i]));
      a[m + 1] = n[m].map(v => m === params.W.length - 1 ? v : activation(v, type));
    });
    return {a, n, loss: a.at(-1).reduce((v, y, i) => v + (y - target[i]) ** 2, 0)};
  }
  function evaluate(params, input, target, type = 'sigmoid') {
    const r = forward(params, input, target, type), M = params.W.length;
    const s = Array(M), dW = Array(M), db = Array(M), df = Array(M);
    for (let m = M - 1; m >= 0; m--) {
      df[m] = r.n[m].map((v, i) => m === M - 1 ? 1 : derivative(v, r.a[m + 1][i], type));
      s[m] = r.n[m].map((v, i) => df[m][i] * (m === M - 1
        ? 2 * (r.a[M][i] - target[i])
        : params.W[m + 1].reduce((acc, row, k) => acc + row[i] * s[m + 1][k], 0)));
      dW[m] = s[m].map(si => r.a[m].map(aj => si * aj));
      db[m] = s[m].slice();
    }
    return {...r, s, dW, db, df};
  }
  function update(params, result, rate) {
    return {W: params.W.map((W, m) => W.map((row, i) => row.map((w, j) => w - rate * result.dW[m][i][j]))),
      b: params.b.map((b, m) => b.map((v, i) => v - rate * result.db[m][i]))};
  }
  const api = {clone, initial, activation, derivative, forward, evaluate, update};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NetworkModel = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
