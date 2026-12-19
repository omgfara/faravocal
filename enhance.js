/* faraVocal: čišćenje šuma, studijski zvuk, MP3 i ZIP izvoz (koristi FFT2 i wav iz engine.js) */

/* Spektralno uklanjanje šuma: profil šuma se uzima iz najtiših 10% snimka */
function denoise(x,amt){
  if(amt<=0)return x;
  const n=2048,h=512,b=n/2+1,f=new FFT2(n),w=new Float64Array(n),re=new Float64Array(n),im=new Float64Array(n);
  for(let i=0;i<n;i++)w[i]=.5-.5*Math.cos(2*Math.PI*i/n);
  const nf=Math.ceil(x.length/h)+4,fill=t=>{const s=(t-3)*h;
    for(let i=0;i<n;i++){const p=s+i;re[i]=(p>=0&&p<x.length?x[p]:0)*w[i];im[i]=0}f.run(re,im,false)};
  const en=new Float64Array(nf);
  for(let t=0;t<nf;t++){let e=0;const s=(t-3)*h;for(let i=0;i<n;i+=4){const p=s+i;if(p>=0&&p<x.length)e+=x[p]*x[p]}en[t]=e}
  const thr=[...en].sort((a,c)=>a-c)[Math.floor(nf*.1)],nz=new Float64Array(b);let cnt=0;
  for(let t=0;t<nf;t++)if(en[t]<=thr){fill(t);for(let k=0;k<b;k++)nz[k]+=Math.hypot(re[k],im[k]);cnt++}
  for(let k=0;k<b;k++)nz[k]/=Math.max(1,cnt);
  const out=new Float32Array(x.length),prev=new Float64Array(b),al=1+2*amt,fl=.04+.3*(1-amt);
  for(let t=0;t<nf;t++){
    fill(t);
    const g=new Float64Array(b);
    for(let k=0;k<b;k++){let v=Math.max(fl,1-al*nz[k]/(Math.hypot(re[k],im[k])+1e-9));v=Math.max(v,prev[k]*.8);prev[k]=g[k]=v}
    for(let k=0;k<n;k++){const q=g[k<b?k:n-k];re[k]*=q;im[k]*=q}
    f.run(re,im,true);
    const s=(t-3)*h;for(let i=0;i<n;i++){const p=s+i;if(p>=0&&p<x.length)out[p]+=re[i]*w[i]/1.5}
  }
  return out;
}

/* Studijski zvuk: EQ preset, blagi de-esser, izravnavanje glasnoće, normalizacija na -1 dBFS */
const PRESETS={
  natural:[],
  clear:[['highpass',90],['peaking',3000,3,1],['highshelf',9000,2]],
  podcast:[['highpass',80],['lowshelf',140,2],['peaking',350,-2,1],['peaking',4000,3,1],['highshelf',12000,2]],
  broadcast:[['highpass',70],['lowshelf',120,3],['peaking',3500,2.5,1],['highshelf',11000,3]],
  warm:[['highpass',70],['lowshelf',200,3],['peaking',3000,-1.5,1],['highshelf',9000,-3]],
  deep:[['highpass',60],['lowshelf',120,4],['peaking',250,2,1],['highshelf',8000,-2]],
};
async function studio(chs,o){
  const n=chs[0].length,ctx=new OfflineAudioContext(2,n,44100),b=ctx.createBuffer(2,n,44100);
  b.copyToChannel(chs[0],0);b.copyToChannel(chs[1],1);
  const s=ctx.createBufferSource();s.buffer=b;let node=s;
  const add=nd=>{node.connect(nd);node=nd};
  for(const[t,fq,g,q]of PRESETS[o.preset]){const f=ctx.createBiquadFilter();f.type=t;f.frequency.value=fq;if(g!=null)f.gain.value=g;if(q)f.Q.value=q;add(f)}
  if(o.deess){const f=ctx.createBiquadFilter();f.type='peaking';f.frequency.value=7000;f.Q.value=2;f.gain.value=-6;add(f)}
  if(o.level){const c=ctx.createDynamicsCompressor();c.threshold.value=-26;c.knee.value=12;c.ratio.value=3;c.attack.value=.01;c.release.value=.2;add(c)}
  node.connect(ctx.destination);s.start();
  const r=await ctx.startRendering(),out=[r.getChannelData(0).slice(),r.getChannelData(1).slice()];
  if(o.normalize){let m=0;for(const c of out)for(let i=0;i<c.length;i++)m=Math.max(m,Math.abs(c[i]));
    const g=m?.891/m:1;for(const c of out)for(let i=0;i<c.length;i++)c[i]*=g}
  return out;
}

/* Izvoz */
function mp3(chs){
  if(!window.lamejs)return wav(chs);
  const e=new lamejs.Mp3Encoder(2,44100,192),pc=a=>{const o=new Int16Array(a.length);for(let i=0;i<a.length;i++)o[i]=Math.max(-1,Math.min(1,a[i]))*32767;return o};
  const L=pc(chs[0]),R=pc(chs[1]),parts=[];
  for(let i=0;i<L.length;i+=1152){const d=e.encodeBuffer(L.subarray(i,i+1152),R.subarray(i,i+1152));if(d.length)parts.push(d)}
  parts.push(e.flush());return new Blob(parts,{type:'audio/mpeg'});
}
const encodeAudio=(chs,fmt)=>fmt==='mp3'?mp3(chs):wav(chs);

const CRC=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
const crc32=u=>{let c=-1;for(let i=0;i<u.length;i++)c=CRC[(c^u[i])&255]^(c>>>8);return(c^-1)>>>0};
async function zip(files){
  const enc=new TextEncoder(),parts=[],cd=[];let off=0;
  for(const f of files){
    const d=new Uint8Array(await f.blob.arrayBuffer()),nm=enc.encode(f.name),c=crc32(d);
    const h=new DataView(new ArrayBuffer(30));h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint32(14,c,true);h.setUint32(18,d.length,true);h.setUint32(22,d.length,true);h.setUint16(26,nm.length,true);
    parts.push(h,nm,d);
    const e=new DataView(new ArrayBuffer(46));e.setUint32(0,0x02014b50,true);e.setUint16(4,20,true);e.setUint16(6,20,true);e.setUint32(16,c,true);e.setUint32(20,d.length,true);e.setUint32(24,d.length,true);e.setUint16(28,nm.length,true);e.setUint32(42,off,true);
    cd.push(e,nm);off+=30+nm.length+d.length;
  }
  const size=cd.reduce((a,p)=>a+p.byteLength,0),end=new DataView(new ArrayBuffer(22));
  end.setUint32(0,0x06054b50,true);end.setUint16(8,files.length,true);end.setUint16(10,files.length,true);end.setUint32(12,size,true);end.setUint32(16,off,true);
  return new Blob([...parts,...cd,end],{type:'application/zip'});
}
