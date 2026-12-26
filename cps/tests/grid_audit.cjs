// Run with node cps/tests/grid_audit.cjs
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.resolve(__dirname,'../index.html'),'utf8');
const start=html.indexOf('function rcGridAudit(');
const audit=Function(html.slice(start,html.indexOf('Object.assign(RC_T.ru',start))+'\nreturn rcGridAudit')();
const sides=['top','bottom','left','right'].map(side=>({side,x:2,y:3}));
const items=[{id:'a',w:20,h:10},{id:'b',w:25,h:15}];
const one={scheme:'a',status:'confirmed',zone:'field',box:[0,0,.04,.03]};
const two={...one,scheme:'b',angle:90,box:[0,0,.03,.075]};
const marks=[one,{...one,box:[.2,.2,.04,.03]},two,{...two,box:[.3,.3,.03,.075]}];
const run=(b=sides,m=marks)=>audit(b,m,items,{w:1000,h:1000});
assert.deepEqual(run().proposal,[2,3]);
for(const change of [{partial:1},{zone:'border'},{status:'suggested'},{scheme:'unknown'},{angle:45}]){
  assert.equal(run(sides,[...marks.slice(0,3),{...two,...change}]).proposal,null);
}
assert.equal(run(sides.slice(1)).proposal,null);
assert.equal(run(sides,[one,one,one,one]).proposal,null);
assert.equal(run([...sides,{side:'top',x:2.5,y:3}]).conflict,true);
assert.equal(run(sides,[...marks,{...one,box:[.1,.1,.06,.03]}]).proposal,null);
assert.equal(run(sides,marks.map(m=>({...m,angle:0}))).proposal,null);
assert.equal(run(sides,[]).proposal,null);
assert.equal(run(sides,[one,one,two,two]).proposal,null);
assert.equal(audit(sides,marks,items,{w:1000,h:1000},[{x:2,y:4}]).proposal,null);
console.log('Grid audit checks passed');
