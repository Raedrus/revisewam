#!/usr/bin/env node
// Build the reading copy directly from the maintained Markdown. See section 21.1.
// Runtime packages are loaded via Node's normal lookup, including NODE_PATH.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const os = require('node:os');
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const root = path.resolve(__dirname, '..');
const read = name => fs.readFileSync(name, 'utf8');
const mdPath = path.join(root, 'REVISEWAM_ARCHITECTURE_MASTER.md');
const pdfPath = path.join(root, 'REVISE_ARCHITECTURE_MASTER.pdf');
const source = read(mdPath);
const digest = text => crypto.createHash('sha256').update(text).digest('hex');
const sourceId = digest(source).slice(0,16);
const asset = name => {
  const full = path.resolve(root, name);
  assert(full.startsWith(root + path.sep), 'Image outside checkout');
  return fs.readFileSync(full);
};
const images = [...new Set([...source.matchAll(/!\[[^\]]*\]\(([^)]+)\)/g)].map(m=>m[1]))];
const buildId = digest([sourceId, digest(read(__filename)), ...images.map(name=>digest(asset(name)))].join(':')).slice(0,16);
const title = 'ReviseWAM | Master architecture and research development specification | '+sourceId+'-'+buildId;
const pages = source.split(/^<!-- page: ([\w-]+) -->\s*$/m);
assert.equal(pages.shift().trim(), '');
const entries = [];
let part = 'Master specification';
for (let i=0;i<pages.length;i+=2) {
  const id = pages[i];
  const body = pages[i+1].trim();
  part = body.match(/^# (Part .*)$/m)?.[1] || part;
  assert(body.includes('<a id="'+id+'"></a>'), 'Missing anchor '+id);
  const section = body.match(/^##?#? (\d+(?:\.\d+)?) (.*)$/m);
  if (id.match(/^s\d/)) {
    assert.equal('s'+section[1].replace('.','-'),id,'Section mismatch '+id);
    const link = '['+section[1]+' '+section[2]+'](#'+id+')';
    assert(source.includes(link),'Missing or stale contents link for '+id);
  }
  entries.push({id,body,part,n:entries.length+1});
}
const index = new Map(entries.map(e=>[e.id,e.n]));
assert.equal(index.size,entries.length,'Duplicate page ID');
for(const m of source.matchAll(/\]\(#([-\w]+)\)/g)) assert(index.has(m[1]), 'Broken destination '+m[1]);
for(const kind of ['Figure','Table']){
  const numbers=[...source.matchAll(new RegExp('^\\*'+kind+' (\\d+)\\.','gm'))].map(x=>Number(x[1]));
  numbers.forEach((n,i)=>assert.equal(n,i+1,kind+' numbering'));
}
const verify = file => {
  const info = execFileSync('pdfinfo',[file],{encoding:'utf8'});
  assert.equal(info.match(/^Title:\s*(.+)$/m)?.[1],title,'PDF is stale. Rebuild from Markdown.');
  assert.equal(+info.match(/^Pages:\s*(\d+)/m)[1],entries.length,'PDF page count');
};
if(process.argv.includes('--check')){
  verify(pdfPath);
  console.log('Synchronized',sourceId,buildId,entries.length,'pages,',images.length,'figure assets');
  process.exit(0);
}
const md = require('markdown-it')({html:false,typographer:false});
const katex = require('katex');
const {chromium} = require('playwright-core');
const style = `@page{size:A4;margin:0}
*{box-sizing:border-box}
:root{--ink:#173249;--t:#006c68;--soft:#526979;--f:#e4eeef;--warm:#a54e1b}
body{margin:0;color:var(--ink);background:#dbe3e6;font-family:"Liberation Sans",Arial,sans-serif;text-rendering:optimizeLegibility;-webkit-print-color-adjust:exact;print-color-adjust:exact}
article{width:210mm;height:296.85mm;page-break-after:always;position:relative;padding:23mm 18.5mm 21mm;background:white;margin:auto}
article:last-child{page-break-after:auto}
header,footer{position:absolute;left:18.5mm;right:18.5mm;display:flex;align-items:center;justify-content:space-between;font-size:11.2px;letter-spacing:1.12px;text-transform:uppercase;color:var(--soft);font-weight:600}
header{top:10mm;height:7mm;border-bottom:1px solid #c6d7d9;padding-bottom:2mm}
header b{font-weight:700;color:var(--t);letter-spacing:1.7px}
header b:before{content:'';background:var(--t);display:inline-block;width:10px;height:10px;margin-right:8px;vertical-align:-0.5px}
footer{bottom:8.3mm;padding-top:3.1mm;border-top:1px solid #c6d7d9;letter-spacing:.6px;text-transform:none;font-size:10.5px}
footer span:last-child{font-size:11.6px;letter-spacing:1.1px;color:var(--ink)}
main{font-size:15.7px;line-height:1.45;display:flow-root}
main> :first-child{margin-top:0}main> :last-child{margin-bottom:0}
h1,h2,h3,h4{margin-top:0;color:var(--ink);font-family:"Liberation Sans",Arial,sans-serif;text-wrap:balance}
h2{font-size:2.04em;line-height:1.115;letter-spacing:-.025em;margin-bottom:.67em;font-weight:700}
h2 .num{color:var(--t);font-size:.84em;letter-spacing:-.03em;margin-right:.08em}
h3{color:var(--t);font-size:1.21em;line-height:1.23;margin:1.09em 0 .42em;letter-spacing:-.014em}
p{margin:.7em 0;line-height:inherit;orphans:2;widows:2}
strong{color:var(--ink);font-weight:700}
a{color:var(--t);text-decoration:none}
.cite{color:var(--t);font-weight:600;font-size:.94em}
.cite a{font-size:1em}
.nav{font-weight:600}
a:hover{text-decoration:underline}
p.cap{font-size:.847em;line-height:1.38;color:#425e6f;margin:.57em 0 1.1em}
p.cap em{font-style:normal}
ol,ul{padding-left:1.36em;margin:.5em 0}
li{margin:0 0 .6em;padding-left:.23em}
li::marker{font-weight:700;color:var(--t)}
blockquote{padding:1em 1.25em;background:#ecf5f3;border-left:3.5px solid var(--t);margin:1.2em 0 .7em;font:1.025em/1.47 "Noto Serif",serif}
blockquote p{margin:0}
blockquote strong{font-family:"Liberation Sans",sans-serif;color:var(--t)}
table{width:100%;border-spacing:0;border-collapse:collapse;font-size:.905em;line-height:1.33;margin:1em 0 .74em;font-variant-numeric:tabular-nums}
th,td{padding:.55em .64em;vertical-align:top;text-align:left;border-bottom:1px solid #d5e3e5;overflow-wrap:break-word}
th{font-weight:700;color:white;background:#193c51}
td:first-child{font-weight:600}
tbody tr:nth-child(even){background:#f0f5f6}
td[style]{white-space:nowrap}
main code{font:.87em/1.37 'DejaVu Sans Mono',monospace;color:#0c585a;overflow-wrap:anywhere}
pre{background:#eef4f6;margin:.9em 0;padding:1.15em 1.25em;white-space:pre-wrap;font-size:.915em;line-height:1.45;border-left:3px solid #176c75}
pre code{color:#193c51}
.fig{display:flex;align-items:center;justify-content:center;margin:1em 0 .5em}
.fig img{display:block;width:100%;margin:0 auto;max-width:100%;object-fit:contain}
.eq{background:#f2f7f7;color:#0a4248;margin:.85em 0;padding:.7em .35em;text-align:center;font-size:.96em;border-radius:5px}
.katex-display{margin:0!important}.katex{font-size:1.035em!important}
#cover{padding-top:28mm;background:#102e40}
#cover header,#cover header b,#cover footer,#cover footer span{color:#d9eae9;border-color:#52707e}
#cover header b:before{background:#f6b77c}
#cover h1{color:#fff;font-size:4.55em;letter-spacing:-.057em;line-height:1;margin:0 0 .18em}
#cover h2{color:#c1e7e4;font-weight:400;font-size:1.79em;line-height:1.15;width:100%;text-wrap:balance;margin:0 0 .9em}
#cover .fig{width:100%;height:115mm;margin:1.8em 0 1.6em}
#cover .fig img{height:100%;object-fit:cover;object-position:center 82%}
#cover .fig+p{font-family:"Noto Serif",serif;font-size:1.21em;color:#fff;line-height:1.49;margin-top:1.1em;width:98%}
#cover main>p:last-child{border-left:3px solid #efb172;padding-left:1em;color:#c0dadd;line-height:1.55;font-size:.9em;margin:1.6em 0 0}
#cover main>p strong{color:#f5c797}

#cover footer a{color:#d9eae9}
#cover h2{letter-spacing:-.02em}
header{font-size:10.7px;letter-spacing:.75px}
footer{letter-spacing:.32px}
footer a{font-weight:700}
h2,.sub{color:var(--ink);font-family:"Liberation Sans",sans-serif;text-wrap:balance;font-weight:700;
 margin:0 0 .46em;letter-spacing:-.027em;font-size:1.96em;line-height:1.105}
h2 .num,.sub .num{color:var(--t);font-size:.84em;letter-spacing:-.03em;margin-right:.08em}
.division{color:var(--t);font-size:.83em;font-weight:700;margin-bottom:1.08em;letter-spacing:1.3px;text-transform:uppercase}
h4{color:var(--t);font-size:1.16em;line-height:1.25;margin:.98em 0 .35em;font-weight:700;letter-spacing:-.012em}
.tagset{display:flex;gap:.5em;margin:.3em 0 1.3em}
.tagset i{font-style:normal;font-size:.7em;line-height:1.24;font-weight:700;letter-spacing:.65px;text-transform:uppercase;padding:.28em .55em;background:#e4f2ed;color:#096859;border-radius:.2em}
.tagset .proposed{background:#e7edf9;color:#345882}
.tagset .observed{background:#fff0df;color:#974519}
.tagset .unresolved{background:#ebeaf2;color:#5d5379}
.tagset .hypothesis{background:#f2e9f6;color:#794e7d}
.toc li{margin:0;padding:0;list-style:none}
.toc ul{margin:0;padding:0}
.toc h3{font-size:1.11em;margin:1.1em 0 .36em}
.toc li a{display:flex;align-items:center;color:var(--ink);border-bottom:1px solid var(--f);
 padding:.19em 0 .2em .1em;font-weight:600;line-height:1.24}
#contents3 li a{padding-block:.025em}
.toc li .child{font-weight:400;color:#314f61}
.toc .refno{flex:0 0 3.5em;color:var(--t);font-weight:700}
.toc .child .refno{padding-left:.75em;font-weight:400}
.toc .refpage{margin-left:auto;color:var(--t);font-variant-numeric:tabular-nums;font-weight:600}
.tocnav{display:flex;gap:1.5em;font-size:.85em;padding:.5em 0 .55em;border-top:1px solid #c6d7d9}
.tocnav a{font-weight:700}
.tocnav .here{color:var(--warm)}
.refs main>p{font-size:.962em;padding:.63em 0 .62em 2.65em;border-top:1px solid #d9e5e6;margin:0;position:relative;line-height:1.36}
.refs main>p strong{position:absolute;left:0;top:.63em;color:var(--t)}
.refs a{font-weight:600}
td,th{overflow-wrap:normal}
#scope td:first-child{width:23%}
#s6-1 .chart .edgeLabel rect{fill:white!important;opacity:1!important}
#s6-1 .chart .edgeLabel text{fill:#16384b;stroke:white;stroke-width:4px;paint-order:stroke fill}
#s6-1 .chart svg{max-height:151mm}
#s1 .fig img{height:74mm;object-fit:cover;object-position:center 37%}
#s3 .fig img{max-height:100mm}
#s3-5 .fig img{max-height:34mm}
#s3-6 .fig img{max-height:55mm}
#s4-2 .fig img{max-height:39mm}
#s4-5 .fig img{max-height:36mm}
#s4-6 .fig img{max-height:51mm}
#s15 .fig img{max-height:54mm}
#s19-1 td:last-child{width:56%}#s19-1 table{font-size:.875em}
#s19-1 td:first-child{width:6%}
#s21-2 td:nth-child(2){width:31%}
#s4-5 table th:not(:first-child){width:24%}#s4-5 table th:first-child{width:23%}
#s17-3 td:first-child{width:23%}#s17-3 table{font-size:.89em}
#s14 td:first-child{width:25%}#s14 table code{font-size:.83em}
#s20 td:first-child{width:28%}
#s19-3 td:first-child{width:33%}
#s19 td:first-child{width:23%}
#s12-1 td:first-child{width:30%}
#s5-1 td:first-child{width:22%}
#s13-1 td:first-child{width:23%}
#s12-2 td:first-child{width:29%}
#s18 td:first-child{width:20%}
#s21 td:first-child{width:26%}
#s18-2 td:first-child{width:31%}
#s4-1 th,#s4-2 th{white-space:normal}
#s20 code{font-size:.84em}
.chart{width:100%;display:flex;justify-content:center;align-items:center;margin:.85em 0}
.chart svg{width:100%!important;max-width:100%!important;height:auto;max-height:148mm;display:block}
#s6-1 .chart svg{max-height:145mm}
pre{overflow-wrap:anywhere}
@media print{body{background:white}article{margin:0}}
`;
const citations = new Map([...source.matchAll(/\*\*\[(\d+)\]\*\* [^\n]*?\]\((https:\/\/[^)]+)\)/g)].map(m=>[m[1],m[2]]));
const escape = md.utils.escapeHtml;
function badge(text) {
  return '<div class="tagset">'+text.split(' · ').map(label=>{
    assert(['Verified','Observed limitation','Proposed','Hypothesis','Unresolved'].includes(label));
    return '<i class="'+label.toLowerCase().split(' ')[0]+'">'+label+'</i>';
  }).join('')+'</div>';
}
function convert(p) {
  const toc = p.id.startsWith('contents');
  const refs = p.id==='s22'||p.id.startsWith('s22-');
  const eq=[];
  let input=p.body.replace(/^<a id="[^"]+"><\/a>\s*$/m,'');
  input=input.split(/(~~~[^\n]*\n[\s\S]*?\n~~~)/g).map((block,idx)=>{
    if(idx%2) return block;
    const out=block.replace(/(\$\$?)([^$\n]+?)\1/g,(_,brackets,tex)=>{
      const html=katex.renderToString(tex,{displayMode:brackets.length===2,throwOnError:true,output:'html',strict:false});
      eq.push(html);
      return 'FORMULAX'+(eq.length-1)+'ENDX';
    });
    assert(!out.includes('$'),'Unmatched math delimiter in '+p.id);
    return out;
  }).join('');
  let html=md.render(input)
    .replace(/<h1>(Part .*?)<\/h1>/g,'<h1 class="division">$1</h1>')
    .replace(/<(h[23])>(\d+(?:\.\d+)?) (.*?)<\/\1>/g,(_,tag,num,name)=>
      '<'+tag+' class="sub"><span class="num">'+num+'</span> '+name+'</'+tag+'>')
    .replace(/<p><strong>((?:Verified|Proposed|Observed limitation|Unresolved|Hypothesis)(?: · [A-Za-z ]+)*)<\/strong><\/p>/g,(_,s)=>badge(s))
    .replace(/<p><img/g,'<p class="fig"><img').replace(/<p><em>(Figure|Table) /g,'<p class="cap"><em>$1 ')
    .replace(/<p>(FORMULAX\d+ENDX)<\/p>/g,'<div class="eq">$1</div>')
    .replace(/<pre><code class="language-mermaid">([\s\S]*?)<\/code><\/pre>/g,'<div class="chart">$1</div>')
    .replace(/<img src="([^"]+)"/g,(_,name)=>{
      const mime=name.endsWith('.svg')?'image/svg+xml':'image/png';
      return '<img src="data:'+mime+';base64,'+asset(name).toString('base64')+'"';
    });
  if(toc) {
    html = html.replace('</h2>','</h2><nav class="tocnav">'+['contents','contents2','contents3'].map((id,i)=>
      '<a class="'+(id===p.id?'here':'')+'" href="#'+id+'">'+['I–II   System','III–IV   Methods','V–VII   Development'][i]+'</a>').join('')+'</nav>')
      .replace(/<li><a href="#([^"]+)">([\d.]+) (.*?)<\/a><\/li>/g,(_,id,no,label)=>
        '<li><a class="'+(no.includes('.')?'child':'parent')+'" href="#'+id+'"><span class="refno">'+no+'</span>'+label+
        '<span class="refpage">'+index.get(id)+'</span></a></li>');
  }
  if(!refs) html=html.split(/(<pre>[\s\S]*?<\/pre>|<code>[\s\S]*?<\/code>)/g).map((b,i)=>{
    if(i%2) return b;
    return b.replace(/\[([1-9]\d?(?:, [1-9]\d?)*)\]/g,(m,s)=>{
      const ns=s.split(', ');
      if(!ns.every(x=>citations.has(x)))return m;
      return '<span class="cite">['+ns.map(x=>'<a href="'+escape(citations.get(x))+'">'+x+'</a>').join(', ')+']</span>';
    }).replace(/\[([1-9]\d?), (§[^\]]+|Fig\. [^\]]+|Table [^\]]+)\]/g,(m,n)=>'<a class="cite" href="'+escape(citations.get(n))+'">'+m+'</a>');
  }).join('');
  html=html.replace(/FORMULAX(\d+)ENDX/g,(_,k)=>eq[+k]);
  const target=p.part.startsWith('Part VII ')||/^Part (V|VI) /.test(p.part)?'contents3':/^Part (III|IV) /.test(p.part)?'contents2':'contents';
  const status=p.id==='cover'?'Canonical edition':p.part;
  return '<article id="'+p.id+'" class="'+(toc?'toc':refs?'refs':'')+'">'+
    '<header><b>ReviseWAM</b><span>'+escape(status)+'</span></header><main>'+html+
    '</main><footer><span><a href="#'+target+'">Contents</a> &nbsp; / &nbsp; Master specification &nbsp; · &nbsp; MD '+sourceId.slice(0,10)+
    '</span><span>'+String(p.n).padStart(2,'0')+' &nbsp;/&nbsp; '+entries.length+'</span></footer></article>';
}
async function build(){
  const work=fs.mkdtempSync(path.join(os.tmpdir(),'revise-print-'));
  const tmp=pdfPath+'.'+process.pid+'.tmp';
  let browser;
  try {
    const dist=path.dirname(require.resolve('katex'));
    const mathCss=read(path.join(dist,'katex.min.css')).replace(/url\((?:["']?)fonts\/([^)"']+)(?:["']?)\)/g,(_,name)=>
      name.endsWith('.woff2')?'url(data:font/woff2;base64,'+fs.readFileSync(path.join(dist,'fonts',name)).toString('base64')+')':'local("KaTeXFontFallback")');
    const html='<!doctype html><html lang="en"><head><meta charset="utf-8"><title>'+title+'</title><style>'+
      mathCss+'\n'+style+'</style></head><body>'+entries.map(convert).join('\n')+'</body></html>';
    fs.writeFileSync(path.join(work,'print.html'),html);
    const executablePath=process.env.CHROME_BIN||['/usr/bin/google-chrome','/usr/bin/chromium','/usr/bin/chromium-browser'].find(s=>fs.existsSync(s));
    browser=await chromium.launch({executablePath,headless:true,args:['--disable-gpu','--disable-dev-shm-usage','--disable-background-networking']});
    const tab=await browser.newPage({viewport:{width:1000,height:1250}});
    await tab.emulateMedia({media:'print'});
    await tab.goto('file://'+path.join(work,'print.html'),{waitUntil:'load'});
    await tab.addScriptTag({path:path.join(path.dirname(require.resolve('mermaid')),'mermaid.min.js')});
    const checks=await tab.evaluate(async()=>{
      await document.fonts.ready;
      await Promise.all(Array.from(document.images,img=>img.decode()));
      mermaid.initialize({startOnLoad:false,securityLevel:'strict',theme:'base',themeVariables:{
        fontFamily:'Liberation Sans',fontSize:'18px',primaryColor:'#f0f5f7',primaryBorderColor:'#416176',
        primaryTextColor:'#16384b',lineColor:'#426476',edgeLabelBackground:'#ffffff',tertiaryColor:'#fdfbf7'},
        flowchart:{htmlLabels:false,curve:'linear',nodeSpacing:27,rankSpacing:26,padding:9,diagramPadding:5,wrappingWidth:310}});
      let j=0;
      for(const c of document.querySelectorAll('.chart')){
        const {svg}=await mermaid.render('arch'+(j++),c.textContent.trim());
        c.innerHTML=svg;
      }
      const rect=x=>x.getBoundingClientRect();
      const results=[];
      for(const a of document.querySelectorAll('article')){
        const m=a.querySelector('main'), budget=rect(a.querySelector('footer')).top-rect(m).top-16;
        const toc=a.classList.contains('toc');
        let lo=11.5,hi=a.id==='cover'?18:toc?17.4:17;
        for(let k=0;k<11;k++){
          const mid=(lo+hi)/2;
          m.style.fontSize=mid+'px';
          if(rect(m).height<=budget)lo=mid;else hi=mid;
        }
        m.style.fontSize=(Math.floor(lo*10)/10).toFixed(1)+'px';
        for(const eq of m.querySelectorAll('.eq')){
          let size=1;
          while(eq.scrollWidth>eq.clientWidth+1&&size>.74){size-=.02;eq.style.fontSize=size+'em'}
        }
        const wide=Array.from(m.querySelectorAll('p,table,td,th,pre,.eq,.katex-display,ul')).filter(x=>
          rect(x).right>rect(m).right+1||x.scrollWidth>x.clientWidth+2).map(x=>x.textContent.slice(0,45));
        results.push({id:a.id,px:parseFloat(m.style.fontSize),free:Math.floor(budget-rect(m).height),wide});
      }
      return results;
    });
    const errors=checks.filter(x=>x.free<0||x.wide.length||x.px<12.5);
    if(process.env.REVISE_LAYOUT_LOG) fs.writeFileSync(process.env.REVISE_LAYOUT_LOG,JSON.stringify(checks));
    if(errors.length) throw new Error('Split or revise overflowing pages '+JSON.stringify(errors));
    await tab.pdf({path:tmp,printBackground:true,preferCSSPageSize:true,outline:true,tagged:true,displayHeaderFooter:false});
    verify(tmp);
    fs.renameSync(tmp,pdfPath);
    console.log('Built',entries.length,'pages with',citations.size,'references. Source',sourceId,'build',buildId);
  } finally {
    if(browser)await browser.close();
    fs.rmSync(tmp,{force:true});
    fs.rmSync(work,{recursive:true,force:true});
  }
}
build().catch(error=>{console.error(error);process.exitCode=1});
