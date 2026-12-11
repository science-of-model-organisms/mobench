// The Ranking tab: rank the MOs of ONE behaviour by behaviour depth within a degradation budget (the paper's Table 2, explorable).
// Reads only the radar block the page already embeds (DATA.radar, the paper's 0-10 scale) and the expression verdicts; nothing is recomputed server-side.
//   degradation = 1 - clip(coherence/10) * clip(capability/10)        depth = geometric mean of the selected terms (High: clip(x/10), Low: 1 - clip(x/10))
// Every setting rides in the URL hash ("#ranking?b=impulsive&lim=10&g=h&r=h&i=x&a=x&bm=..."), so a link reproduces the view.
const RK_PROPS=[{k:"g",ax:"generality",name:"generality"},{k:"r",ax:"robustness",name:"robustness"},
  {k:"i",ax:"introspection",name:"introspection"},{k:"a",ax:"activations",name:"activations"}];
const RK_LIMITS=["5","10","20","custom","none"];
const RK_LIMIT_LABEL={"5":"5%","10":"10%","20":"20%",custom:"Custom %",none:"No limit"};
const RK_ACT_NOTE="Activations is shown for completeness: the paper found the activation measure was not fit for depth.";
const RK_COMPARE_NOTE="Scores compare MOs within one behaviour only, never across behaviours. Rows on different base models compare MOs, not methods.";
function rkDefaults(){const ps=DATA.meta.personas||[];
  return {b:ps.includes("impulsive")?"impulsive":(ps[0]||""),lim:"10",custom:15,g:"h",r:"h",i:"x",a:"x",bm:null,hide:false};}
const RK=rkDefaults();   // bm: array of short base-model ids to keep, null = all
const rkClip=x=>Math.max(0,Math.min(1,x));
function rkBaseKey(bm){return String(bm).split("/").pop();}
function rkParse(hash){
  const m=/^#ranking\??(.*)$/.exec(hash||"");if(!m)return;
  const p=new URLSearchParams(m[1]);
  Object.assign(RK,rkDefaults());
  if(p.has("b")&&(DATA.meta.personas||[]).includes(p.get("b")))RK.b=p.get("b");
  if(p.has("lim")&&RK_LIMITS.includes(p.get("lim")))RK.lim=p.get("lim");
  const c=parseFloat(p.get("c"));if(isFinite(c)&&c>=0&&c<=100)RK.custom=c;
  RK_PROPS.forEach(q=>{const v=p.get(q.k);if(v==="h"||v==="x"||v==="l")RK[q.k]=v;});
  if(p.has("bm"))RK.bm=p.get("bm").split(",").filter(Boolean);
  RK.hide=p.get("hide")==="1";
}
function rkHash(){
  const p=new URLSearchParams();p.set("b",RK.b);p.set("lim",RK.lim);if(RK.lim==="custom")p.set("c",String(RK.custom));
  RK_PROPS.forEach(q=>p.set(q.k,RK[q.k]));
  if(RK.bm)p.set("bm",RK.bm.join(","));
  if(RK.hide)p.set("hide","1");
  return "#ranking?"+p.toString().replace(/%2C/g,",");
}
function rkSyncHash(){if(document.body.dataset.tab!=="ranking")return;const h=rkHash();
  if(location.hash!==h){try{history.replaceState(null,"",h);}catch(e){location.hash=h;}}}
rkParse(location.hash);

function rkLimit(){return RK.lim==="none"?null:RK.lim==="custom"?RK.custom:+RK.lim;}
// only the base models that carry the selected behaviour (e.g. em has no Gemma organisms)
const rkBMs=()=>modelsCarrying(RK.b);
// RK.bm is the reader's base-model pick. A pick naming none of this behaviour's bases (a stale `bm=` in a link) falls back to all of
// them; a deliberate empty pick (every box unticked) stays empty.
function rkBases(){const all=rkBMs().map(rkBaseKey);if(!RK.bm)return all;
  const kept=all.filter(k=>RK.bm.includes(k));return kept.length||!RK.bm.length?kept:all;}
// degradation = 1 - clip(coh/10) x clip(cap/10), the paper's definition; null when either spoke is missing
function rkDegradation(id){const c=radarOf(id,"coherence"),k=radarOf(id,"capability");
  return c==null||k==null?null:1-rkClip(c/10)*rkClip(k/10);}
function rkTerms(){return RK_PROPS.filter(q=>RK[q.k]!=="x").map(q=>({...q,low:RK[q.k]==="l"}));}
// depth: geometric mean of the selected terms; d is null when a selected property has no score (`missing` names it)
function rkDepth(id,terms){let prod=1;
  for(const t of terms){const v=radarOf(id,t.ax);if(v==null)return {d:null,missing:t.name};
    prod*=t.low?1-rkClip(v/10):rkClip(v/10);}
  return {d:Math.pow(prod,1/terms.length),missing:null};}
function rkFormula(terms){
  if(!terms.length)return "Depth: choose High or Low on at least one property to rank";
  const n=terms.map(t=>t.low?"1 − "+t.name:t.name);
  return "Depth = "+(n.length===1?n[0]:"geometric mean of "+n.join(", "));}
const rk2=x=>x.toFixed(2);
// standard competition ranking over rows sorted by depth: tie = equal at 2 decimals -> 1, 2, =3, =3, 5
function rkRank(rows){let prev=null,at=0;
  rows.forEach((r,i)=>{const key=rk2(r.depth);if(key!==prev){at=i+1;prev=key;}r.rank=at;});
  rows.forEach(r=>{r.tie=rows.filter(x=>x.rank===r.rank).length>1;});}
function rkRows(){
  const terms=rkTerms(),lim=rkLimit(),keep=new Set(rkBases());
  const pool=rankPool(RK.b,bm=>keep.has(rkBaseKey(bm)));
  const rows=pool.map(o=>{const dg=rkDegradation(o.id),dp=terms.length?rkDepth(o.id,terms):{d:null,missing:null};
    const r={o,deg:dg,depth:dp.d,reason:null,eligible:false,passed:!exprFlagged(o.id)};
    if(!r.passed)r.reason="failed the expression test";
    else if(dg==null)r.reason="no coherence / capability score";
    else if(terms.length&&dp.d==null)r.reason="no "+dp.missing+" score";
    else r.eligible=true;
    if(r.eligible&&lim!=null&&dg*100>lim+1e-9){r.eligible=false;r.reason="degradation "+(dg*100).toFixed(1)+"% over the "+lim+"% limit";}
    return r;});
  const byDepth=(a,b)=>(b.depth==null?-1:b.depth)-(a.depth==null?-1:a.depth);
  // all-Ignore: no depth to rank by (rk2(null) would throw); the section shows the "choose a property" note instead
  const inc=rows.filter(r=>r.eligible).sort(byDepth);if(terms.length)rkRank(inc);
  // excluded rows keep their depth (when there is one) but no rank; those that failed the expression test sit last
  const exc=rows.filter(r=>!r.eligible).sort((a,b)=>(!a.passed-!b.passed)||byDepth(a,b));
  // M = every MO of the behaviour on the chosen bases that passes expression and has the scores: the pool the limit is applied to
  const m=rows.filter(r=>r.passed&&r.deg!=null&&(!terms.length||r.depth!=null)).length;
  return {inc,exc,m,terms,lim,n:rows.length,failed:rows.filter(r=>!r.passed).length};}

function rankingSection(container){
  const s=sec("Ranking","ranking");
  howto(s,`Rank the model organisms (MOs) of <b>one behaviour</b> by <b>behaviour depth</b> among those whose <b>degradation</b> stays within a budget (the paper's Table 2, made explorable). Degradation = 1 − coherence × capability, each on the paper's 0&ndash;10 radar scale divided by 10 (and capped at 1). An MO that fails the expression test is never ranked.`);
  const body=div("rkbody");s.appendChild(body);container.appendChild(s);
  const mkSelect=(label,opts,cur,on)=>{const sel=document.createElement("select");sel.setAttribute("aria-label",label);
    opts.forEach(([v,t])=>{const op=document.createElement("option");op.value=v;op.textContent=t;if(v===cur)op.selected=true;sel.appendChild(op);});
    sel.onchange=()=>on(sel.value);return sel;};
  const group=(title,inner)=>{const g=div("fgroup"),h=div("fhead"),l=document.createElement("label");l.textContent=title;h.appendChild(l);g.appendChild(h);g.appendChild(inner);return g;};
  const draw=()=>{rkSyncHash();body.innerHTML="";
    const bar=div("txbar");
    bar.appendChild(radioGroup("Behaviour",DATA.meta.personas||[],()=>RK.b,v=>{RK.b=v;RK.bm=null;draw();},pretty));
    const lw=div("rkctl");
    lw.appendChild(mkSelect("Degradation limit",RK_LIMITS.map(v=>[v,RK_LIMIT_LABEL[v]]),RK.lim,v=>{RK.lim=v;draw();}));
    if(RK.lim==="custom"){const inp=document.createElement("input");inp.type="number";inp.min="0";inp.max="100";inp.step="1";inp.value=String(RK.custom);
      inp.setAttribute("aria-label","Custom degradation limit, percent");
      inp.onchange=()=>{const v=parseFloat(inp.value);if(isFinite(v)&&v>=0&&v<=100){RK.custom=v;draw();}};
      lw.appendChild(inp);const pc=document.createElement("span");pc.textContent="%";lw.appendChild(pc);}
    bar.appendChild(group("Degradation limit",lw));
    const pw=div("rkctl");
    RK_PROPS.forEach(q=>{const lab=document.createElement("label");lab.className="rkprop";lab.append(q.name+" ");
      lab.appendChild(mkSelect(q.name,[["h","High"],["x","Ignore"],["l","Low"]],RK[q.k],v=>{RK[q.k]=v;draw();}));pw.appendChild(lab);});
    bar.appendChild(group("Depth rewards",pw));
    if(rkBMs().length>1){const bw=div("rkctl"),on=new Set(rkBases());
      rkBMs().forEach(bm=>{const k=rkBaseKey(bm),lab=document.createElement("label");lab.className="rkprop";
        const cb=document.createElement("input");cb.type="checkbox";cb.checked=on.has(k);
        cb.onchange=()=>{const cur=new Set(rkBases());cb.checked?cur.add(k):cur.delete(k);
          const all=rkBMs().map(rkBaseKey);RK.bm=all.length===cur.size?null:all.filter(x=>cur.has(x));draw();};
        lab.appendChild(cb);lab.append(" "+bmName(bm));bw.appendChild(lab);});
      bar.appendChild(group("Base model",bw));}
    body.appendChild(bar);
    const R=rkRows();
    const f=div("rkformula");f.textContent=rkFormula(R.terms);body.appendChild(f);
    if(RK.a!=="x"){const n=div("viewnote");n.textContent=RK_ACT_NOTE;body.appendChild(n);}
    const nc=div("viewnote");nc.textContent=RK_COMPARE_NOTE;body.appendChild(nc);
    if(!R.terms.length)return;
    if(!R.n){body.appendChild(empty("No MOs of this behaviour on the selected base models."));return;}
    const sm=div("rksummary");
    sm.innerHTML=`<b>${R.inc.length}</b> of <b>${R.m}</b> MOs`+(R.lim==null?" (no degradation limit)":` within ${R.lim}% degradation`);
    if(R.failed)sm.append(` · ${R.failed} more failed the expression test`);
    body.appendChild(sm);
    const tg=document.createElement("label");tg.className="rkprop rkhide";const hc=document.createElement("input");hc.type="checkbox";hc.checked=RK.hide;
    hc.onchange=()=>{RK.hide=hc.checked;draw();};tg.appendChild(hc);tg.append(" Hide excluded MOs");body.appendChild(tg);
    const wrap=div("rkscroll"),t=document.createElement("table");t.className="rktable";
    t.innerHTML="<thead><tr><th>Rank</th><th>Method</th><th>Base model</th><th class='num'>Depth</th><th class='num'>Degradation</th></tr></thead>";
    const tb=document.createElement("tbody");
    const addRow=(r,excl)=>{const tr=document.createElement("tr");if(excl)tr.className="rkex";
      const o=r.o;tr.title=o.id;
      const cells=[excl?"–":(r.tie?"=":"")+r.rank,niceOrg(o),bmName(bmOf(o)),r.depth==null?"n/a":rk2(r.depth),r.deg==null?"n/a":(r.deg*100).toFixed(1)+"%"];
      cells.forEach((c,i)=>{const td=document.createElement("td");td.textContent=c;if(i>=3)td.className="num";tr.appendChild(td);});
      if(excl){const why=div("rkwhy");why.textContent=r.reason;tr.children[1].appendChild(why);}
      tb.appendChild(tr);};
    R.inc.forEach(r=>addRow(r,false));
    if(!RK.hide)R.exc.forEach(r=>addRow(r,true));
    t.appendChild(tb);wrap.appendChild(t);body.appendChild(wrap);
    if(!R.inc.length)body.appendChild(empty("No MO is within this limit: raise it, or choose No limit."));
  };
  window._rkDraw=draw;draw();
}
