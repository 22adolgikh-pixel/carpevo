// Run with node cps/tests/kerimov_catalog.cjs
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.resolve(__dirname,'../index.html'),'utf8');
const code=html.slice(html.indexOf('// Kerimov II,'),html.indexOf('const TYPEF='));
const {kGet,kMatch}=Function(code+'\nreturn {kGet,kMatch}')();
const row=(table,fig,name_az)=>({id:'t'+table+'_f'+String(fig).padStart(2,'0'),table,fig,name_az,sheet:'kerimov_vol1_patterns/page.jpg'});
const apple=row(148,2,'alma ələm');
assert.equal(kGet(apple).ref,'147.2');
assert.equal(kGet(apple).key,'small');
assert.equal(kGet(row(193,2,'alma ələm')).ref,'191.3');
assert.equal(kGet(row(131,1,'Medaxil')).ref,'130.11');
assert.equal(kGet(row(135,10,'Burma')).key,'bead');
assert.equal(kGet(row(134,1,'tək su')).key,'su');
for(const term of ['147.2','t148_f02','алма элям','alma elem','малая кайма','Qaraqaşlı'])assert(kMatch(apple,term),term);
assert(!kMatch(row(66,8,'alma'),'алма элям'));
assert(!kGet({...apple,sheet:'other/page.jpg'}).ref);
assert(!kGet(row(130,1,'')).ref);
console.log('Kerimov checks passed');

// Qaraqaşlı top run, 39..69 px. Exercise the actual Studio filter without a text query.
const filter=html.slice(html.indexOf('const K_PAGE='),html.indexOf('function rcThumb('));
const R={rug:{title:'Qaraqaşlı'},idx:{items:[{...apple,depth:25,period:20,repeats:true}]},onlyNear:true,photoP:48};
const {rcCandidates,rcNear}=Function('R','kGet',filter+'\nreturn {rcCandidates,rcNear}')(R,kGet);
const candidates=()=>rcCandidates({frame:{field:[208,201,562,1198]},rect:{w:978,h:1600}},{side:'top',d0:39,d1:69});
assert.deepEqual([0.699,0.70,1.30,1.301].map(rcNear),[false,true,true,false]);
assert.deepEqual(candidates()[0].trim,[4,4]);
assert.equal(candidates()[0].nat,600/17);
R.onlyNear=false;
assert.equal(candidates()[0].nat,24);
R.src2={scheme:apple,trim:[2,3]};
assert.equal(candidates()[0].nat,30);
R.photoP=null;
assert.equal(candidates()[0].ratio,null);
assert.equal(R.idx.items[0].depth,25);
console.log('Border scale checks passed');
