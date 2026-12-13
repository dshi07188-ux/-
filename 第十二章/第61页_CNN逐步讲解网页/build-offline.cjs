const fs=require('node:fs'),path=require('node:path');
const root=__dirname;
let h=fs.readFileSync(path.join(root,'dist/index.html'),'utf8');
const css=fs.readFileSync(path.join(root,'dist/style.css'),'utf8');
const js=['model.js','app.js'].map(name=>fs.readFileSync(path.join(root,'dist',name),'utf8').replace(/<\/script/gi,'<\\/script')).join('\n;\n');
h=h.replace('<link rel="stylesheet" href="style.css">','<style>'+css+'</style>')
  .replace('<script src="model.js" defer></script><script src="app.js" defer></script>','')
  .replace('</body>','<script>'+js+'</script></body>')
  .replace(/src="(assets\/[^"]+\.png)"/g,(_,p)=>'src="data:image/png;base64,'+fs.readFileSync(path.join(root,'dist',p)).toString('base64')+'"');
const output=path.join(root,'第61页_CNN逐步讲解.html');fs.writeFileSync(output,h);console.log('Built: '+output);
