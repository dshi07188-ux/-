// Bundle the static page as a self-contained HTML file for classroom use.
const fs=require('node:fs');
const path=require('node:path');
const base=__dirname;
let html=fs.readFileSync(path.join(base,'dist/index.html'),'utf8');
const css=['style.css','nwpu-theme.css'].map(name=>fs.readFileSync(path.join(base,'dist',name),'utf8')).join('\n');
const js=['model.js','app.js'].map(name=>fs.readFileSync(path.join(base,'dist',name),'utf8').replace(/<\/script/gi,'<\\/script')).join('\n;\n');
html=html.replace('<link rel="stylesheet" href="style.css">','<style>'+css+'</style>')
  .replace('<link rel="stylesheet" href="nwpu-theme.css">','')
  .replace('<script src="model.js" defer></script><script src="app.js" defer></script>','')
  .replace('</body>','<script>'+js+'</script>\n</body>');
html=html.replace(/src="(assets\/[^"]+\.png)"/g,(_,asset)=>'src="data:image/png;base64,'+fs.readFileSync(path.join(base,'dist',asset)).toString('base64')+'"');
const destination=path.join(base,'Part03_前向与反向传播动画.html');
fs.writeFileSync(destination,html);
console.log('Built offline HTML: '+destination);
