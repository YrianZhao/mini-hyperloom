// Optional local component checks using Node's built-in VM. No browser or network.
"use strict";
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const raw = fs.readFileSync(process.argv[2] || 'night/report/final/compare.html', 'utf8');
const table = raw.match(/<script id="data" type="application\/json">([^<]+)<\/script>/)[1];
const code = raw.match(/<script>([\s\S]*?)<\/script>/)[1];
const decoded=JSON.parse(table);
const elem = new Map();
for(const k of raw.matchAll(/\bid="([a-z]+)"/g)){
  assert(!elem.has(k[1]));
  elem.set(k[1],{value:"", children:[], innerHTML:"", textContent:"",
    replaceChildren(...items){this.children=items;},
    addEventListener(kind,fn){this[kind]=fn;}});
}
const get=k=>elem.get(k);
get('data').textContent=table;
const context=vm.createContext({document:{getElementById:get}, Option:class{constructor(name,value){this.name=name;this.value=value;}}},{codeGeneration:{strings:false,wasm:false}});
vm.runInContext(code,context,{timeout:2000});
const options=k=>get(k).children.map(z=>z.value);
const select=(k,v)=>{assert(options(k).includes(v));get(k).value=v;get(k).change();};
const checked=new Set();
let tested=0,matched=0;
function walk(keys){
 if(keys.length){
   for(const k of options(keys[0])){
     select(keys[0],k);
     walk(keys.slice(1));
   }
   return;
 }
 let [band,mode,level,engine,task,metric]=['band','mode','level','engine','task','metric'].map(k=>get(k).value);
 const subset=decoded.episodes.filter(x=>x.band===band&&x.mode===mode&&x.effort===level&&(engine==='all'||engine===x.engine)&&(task==='all'||task===x.task));
 assert(subset.length>0&&subset.length%3===0);
 const n=subset.length/3;
 assert(get('summary').textContent.startsWith(n+' 道配对题'));
 assert(options('focus').length===n);
 for(const part of ['cards','efforts','baselines','bytask','pairs','drill','live','pools']){
   assert(!/NaN|Infinity|undefined|\[object Object\]/.test(get(part).innerHTML),part);
 }
 assert(!(mode==='batch'&&metric==='kept'));
 const multi=mode==='adaptive'&&['primary','cap'].includes(band);
 assert.equal(get('levels').hidden,!multi);
 if(multi){
    const items=[...get('efforts').innerHTML.matchAll(/<strong>([\d.]+)<\/strong>/g)];
    assert.equal(items.length,9);
    assert.equal((get('efforts').innerHTML.match(/class='selected'/g)||[]).length,3);
    const tags=new Set(subset.map(x=>x.tag+'/'+x.task));
    for(const [i,m] of decoded.models.entries())for(const [j,l] of ['low','high','max'].entries()){
      const alternatives=decoded.episodes.filter(x=>tags.has(x.tag+'/'+x.task)&&x.mode===mode&&x.method===m&&x.effort===l);
      assert.equal(alternatives.length,n);
      const v=alternatives.reduce((s,x)=>s+x[metric],0)/n;
      assert(Math.abs(Number(items[i*3+j][1])-v)<=.000500001);
    }
 }else assert.equal(get('efforts').innerHTML,"");
 const numbers=Array.from(get('cards').innerHTML.matchAll(/class='num'>([^<]+)</g),m=>m[1]);
 for(const [i,m] of decoded.models.entries()){
    const g=subset.filter(x=>x.method===m);
    const calculated=g.reduce((s,x)=>s+x[metric],0)/n;
    assert(Math.abs(Number(numbers[i])-calculated)<=.000500001);
 }
 for(const row of subset)checked.add(row.path);
 tested++;
 if(engine==='all'&&task==='all'&&metric===(mode==='batch'?'auto_kept':'kept')){
   for(const k of options('focus')){
     select('focus',k);
     const links=Array.from(get('drill').innerHTML.matchAll(/href='\.\.\/\.\.\/([^']+)'/g),m=>m[1]);
     assert.equal(links.length,3);
     for(const path of links)assert(subset.some(z=>z.path===path));
     matched+=links.length;
   }
 }
}
walk(['band','mode','level','engine','task','metric']);
const planLinks=new Set();
for(const t of options('pblock')){
  select('pblock',t);
  for(const regime of options('pregime')){
    select('pregime',regime);
    const board=decoded.portfolios.find(r=>r.tag===t&&r.regime===regime);
    assert(get('pstats').textContent.includes(Number(board.n).toLocaleString("zh-CN")));
    for(const l of options('peffort')){
      select('peffort',l);
      const table=get('pchoices').innerHTML;
      assert(!/NaN|undefined|null|Infinity|\[object Object\]/.test(table));
      const links=Array.from(table.matchAll(/href='\.\.\/\.\.\/([^']+)'/g),m=>m[1]);
      assert.equal(links.length,3);
      for(const [i,path] of links.entries()){
        const d=board.decisions.find(r=>r.model===decoded.models[i]&&r.effort===l);
        assert.equal(path,d.path);
        assert(table.includes(d.selected.join(" / ")));
        assert.equal(d.attempts_detail.length,3);
        planLinks.add(path);
      }
    }
  }
}
assert.equal(planLinks.size,decoded.portfolios.flatMap(b=>b.decisions).length);
get('reset').click();
assert.equal(get('band').value,'primary');
assert.equal(get('level').value,'high');
assert.equal(get('metric').value,'kept');
assert.equal(checked.size,decoded.episodes.length);
assert.equal(matched,decoded.episodes.length);
console.log('Checked',tested,'filters,',matched,'episode links and',planLinks.size,'portfolio links with isolated JS and DOM stubs.');
