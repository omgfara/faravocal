/* faraVocal engine: UVR MDX-Net (Kim_Vocal_2) u pregledniku preko onnxruntime-web */
const SR=44100,N=7680,H=1024,F=3072,T=256,CH=H*(T-1),TRIM=N/2,GEN=CH-2*TRIM;
const MODEL_LOCAL='models/Kim_Vocal_2.onnx';
const MODEL_HF='https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx';

class FFT2{constructor(n){this.n=n;const b=Math.log2(n);this.rev=new Uint32Array(n);
  for(let i=0;i<n;i++){let r=0;for(let j=0;j<b;j++)if(i>>j&1)r|=1<<(b-1-j);this.rev[i]=r}
  this.c=new Float64Array(n/2);this.s=new Float64Array(n/2);
  for(let i=0;i<n/2;i++){this.c[i]=Math.cos(2*Math.PI*i/n);this.s[i]=-Math.sin(2*Math.PI*i/n)}}
  run(re,im,inv){const n=this.n,r=this.rev;
    for(let i=0;i<n;i++){const j=r[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let len=2;len<=n;len<<=1){const h=len>>1,st=n/len;
      for(let i=0;i<n;i+=len)for(let k=0;k<h;k++){
        const wr=this.c[k*st],wi=inv?-this.s[k*st]:this.s[k*st],a=i+k,b=a+h;
        const xr=re[b]*wr-im[b]*wi,xi=re[b]*wi+im[b]*wr;
        re[b]=re[a]-xr;im[b]=im[a]-xi;re[a]+=xr;im[a]+=xi}}
    if(inv)for(let i=0;i<n;i++){re[i]/=n;im[i]/=n}}}

/* N=7680 nije stepen dvojke, pa koristimo Bluesteinov algoritam */
class DFT{constructor(n){this.n=n;let m=1;while(m<2*n-1)m<<=1;this.m=m;this.f=new FFT2(m);
  this.wr=new Float64Array(n);this.wi=new Float64Array(n);
  for(let k=0;k<n;k++){const a=Math.PI*((k*k)%(2*n))/n;this.wr[k]=Math.cos(a);this.wi[k]=-Math.sin(a)}
  this.br=new Float64Array(m);this.bi=new Float64Array(m);
  for(let k=0;k<n;k++){this.br[k]=this.wr[k];this.bi[k]=-this.wi[k];if(k){this.br[m-k]=this.br[k];this.bi[m-k]=this.bi[k]}}
  this.f.run(this.br,this.bi,false);this.ar=new Float64Array(m);this.ai=new Float64Array(m)}
  run(re,im,inv){const{n,m,ar,ai,wr,wi,br,bi}=this;
    if(inv)for(let k=0;k<n;k++)im[k]=-im[k];
    ar.fill(0);ai.fill(0);
    for(let k=0;k<n;k++){ar[k]=re[k]*wr[k]-im[k]*wi[k];ai[k]=re[k]*wi[k]+im[k]*wr[k]}
    this.f.run(ar,ai,false);
    for(let k=0;k<m;k++){const x=ar[k]*br[k]-ai[k]*bi[k];ai[k]=ar[k]*bi[k]+ai[k]*br[k];ar[k]=x}
    this.f.run(ar,ai,true);
    for(let k=0;k<n;k++){re[k]=ar[k]*wr[k]-ai[k]*wi[k];im[k]=ar[k]*wi[k]+ai[k]*wr[k]}
    if(inv)for(let k=0;k<n;k++){re[k]/=n;im[k]=-im[k]/n}}}

let dft,win,env,sess,device;
const re=new Float64Array(N),im=new Float64Array(N);
function init(){
  if(dft)return;dft=new DFT(N);win=new Float64Array(N);
  for(let i=0;i<N;i++)win[i]=.5-.5*Math.cos(2*Math.PI*i/N);
  env=new Float64Array(CH+N);
  for(let t=0;t<T;t++)for(let i=0;i<N;i++)env[t*H+i]+=win[i]*win[i];
}
const reflect=x=>{const p=new Float32Array(CH+N);p.set(x,TRIM);
  for(let j=1;j<=TRIM;j++){p[TRIM-j]=x[j];p[TRIM+CH-1+j]=x[CH-1-j]}return p};

/* kanali su zapakovani kao re=L, im=R, pa jedan DFT obradi oba */
function stft(l,r){
  const x=new Float32Array(4*F*T),pl=reflect(l),pr=reflect(r);
  for(let t=0;t<T;t++){
    for(let i=0;i<N;i++){re[i]=pl[t*H+i]*win[i];im[i]=pr[t*H+i]*win[i]}
    dft.run(re,im,false);
    for(let k=3;k<F;k++){ // prva tri pojasa se nuliraju kao u UVR-u
      const a=re[k],b=im[k],c=re[N-k],d=im[N-k];
      x[k*T+t]=(a+c)/2;x[(F+k)*T+t]=(b-d)/2;x[(2*F+k)*T+t]=(b+d)/2;x[(3*F+k)*T+t]=-(a-c)/2}
  }
  return x;
}
function istft(y){
  const oL=new Float64Array(CH+N),oR=new Float64Array(CH+N);
  for(let t=0;t<T;t++){
    re.fill(0);im.fill(0);
    for(let k=0;k<F;k++){
      const lr=y[k*T+t],li=y[(F+k)*T+t],rr=y[(2*F+k)*T+t],ri=y[(3*F+k)*T+t];
      re[k]=lr-ri;im[k]=li+rr;
      if(k){re[N-k]=lr+ri;im[N-k]=-li+rr}}
    dft.run(re,im,true);
    for(let i=0;i<N;i++){oL[t*H+i]+=re[i]*win[i];oR[t*H+i]+=im[i]*win[i]}
  }
  const a=new Float32Array(CH),b=new Float32Array(CH);
  for(let i=0;i<CH;i++){const e=env[TRIM+i]||1;a[i]=oL[TRIM+i]/e;b[i]=oR[TRIM+i]/e}
  return[a,b];
}

async function loadModel(say){
  if(sess)return;
  ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  say('Učitavam AI model (67 MB). Prvi put traje duže, kasnije ga preglednik pamti.');
  let buf;
  try{const r=await fetch(MODEL_LOCAL);if(!r.ok)throw 0;buf=await r.arrayBuffer()}
  catch{const r=await fetch(MODEL_HF);if(!r.ok)throw new Error('Model se nije mogao preuzeti.');buf=await r.arrayBuffer()}
  for(const ep of['webgpu','wasm']){
    try{sess=await ort.InferenceSession.create(buf,{executionProviders:[ep]});device=ep;return}catch(e){console.warn(ep,e)}
  }
  throw new Error('Preglednik ne može pokrenuti AI model.');
}

async function separate(buf,maxSec,say){
  init();await loadModel(say);
  const n0=maxSec?Math.min(buf.length,maxSec*SR):buf.length;
  const L=buf.getChannelData(0).slice(0,n0),R=(buf.numberOfChannels>1?buf.getChannelData(1):buf.getChannelData(0)).slice(0,n0);
  const pad=GEN-(n0%GEN),tot=TRIM+n0+pad+TRIM;
  const mL=new Float32Array(tot),mR=new Float32Array(tot);mL.set(L,TRIM);mR.set(R,TRIM);
  const vL=new Float32Array(n0+pad),vR=new Float32Array(n0+pad);
  for(let i=0;i<n0+pad;i+=GEN){
    say(`AI razdvaja glas i muziku… ${Math.round(i/(n0+pad)*100)}%`);
    await new Promise(r=>setTimeout(r));
    const inp=stft(mL.subarray(i,i+CH),mR.subarray(i,i+CH));
    const out=await sess.run({[sess.inputNames[0]]:new ort.Tensor('float32',inp,[1,4,F,T])});
    const[a,b]=istft(out[sess.outputNames[0]].data);
    vL.set(a.subarray(TRIM,TRIM+GEN),i);vR.set(b.subarray(TRIM,TRIM+GEN),i);
  }
  const g=1.009,voice=[new Float32Array(n0),new Float32Array(n0)],music=[new Float32Array(n0),new Float32Array(n0)];
  for(let i=0;i<n0;i++){voice[0][i]=vL[i]*g;voice[1][i]=vR[i]*g;music[0][i]=L[i]-voice[0][i];music[1][i]=R[i]-voice[1][i]}
  return{voice,music,device:device==='webgpu'?'GPU':'CPU'};
}

function wav(ch,sr=SR){
  const[l,r]=ch,n=l.length,b=new DataView(new ArrayBuffer(44+n*4));
  const w=(o,s)=>[...s].forEach((c,i)=>b.setUint8(o+i,c.charCodeAt(0)));
  w(0,'RIFF');b.setUint32(4,36+n*4,true);w(8,'WAVEfmt ');b.setUint32(16,16,true);b.setUint16(20,1,true);
  b.setUint16(22,2,true);b.setUint32(24,sr,true);b.setUint32(28,sr*4,true);b.setUint16(32,4,true);b.setUint16(34,16,true);
  w(36,'data');b.setUint32(40,n*4,true);
  const c=x=>Math.max(-1,Math.min(1,x))*32767;
  for(let i=0;i<n;i++){b.setInt16(44+i*4,c(l[i]),true);b.setInt16(46+i*4,c(r[i]),true)}
  return new Blob([b],{type:'audio/wav'});
}
