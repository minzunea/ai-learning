// 북극 해빙·기온 지도를 그리는 공용 코드. 빌드할 때 두 HTML에 그대로 삽입된다.
async function unpack(s,T){
  const b=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  return new T(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}
// geo: 육지 마스크·투영·해안선, lats/lons: 5도 기온 격자, step: 해빙 농도 저장 간격(%)
async function createPolarMap({geo,lats,lons,noCell,step}){
  const LIM=10,SC=4; // 원본 한 칸(25km)을 4픽셀로 그린다
  const [mask,idx]=await Promise.all([unpack(geo.mask,Uint8Array),unpack(geo.index,Uint16Array)]);
  const MW=geo.w,MH=geo.h,[PX,PY]=geo.pole,R60=geo.r60,RB=Math.ceil(R60)+1,pos=new Int32Array(mask.length);
  let nSea=0;for(let i=0;i<mask.length;i++)pos[i]=mask[i]?-1:nSea++;
  const hex=s=>[1,3,5].map(i=>parseInt(s.substr(i,2),16));
  const ICE=['#0e3d7e','#1757ac','#2370cd','#519ced','#9dc8f7','#f4f9ff'].map(hex);
  const TMP=['#0f4a96','#338ced','#9dc8f7','#efefef','#f3aaa6','#dc3c3d','#8a1519'].map(hex);
  const LAND=[176,172,164],COAST=[96,94,90],HOLE=[128,128,128];
  function ramp(R,t){t=Math.max(0,Math.min(1,t))*(R.length-1);const i=Math.min(R.length-2,t|0),f=t-i;return R[i].map((v,k)=>v+(R[i+1][k]-v)*f)}
  const css=R=>`linear-gradient(90deg,${R.map(c=>`rgb(${c})`).join()})`;
  const px=new DataView(new ArrayBuffer(4)),u32=c=>{c.forEach((v,i)=>px.setUint8(i,Math.round(v)));px.setUint8(3,255);return new Uint32Array(px.buffer)[0]};
  const HOLE32=u32(HOLE),iceLut=new Uint32Array(256).fill(HOLE32);
  for(let i=0;i*step<=100;i++)iceLut[i]=u32(ramp(ICE,i*step/100));
  const tmpLut=Uint32Array.from({length:LIM*20+1},(_,i)=>u32(ramp(TMP,i/(LIM*20))));
  // 기온 지도는 북위 60도 이북만 잘라 크게 보여 준다.
  const BOX={mapIce:[0,0,MW,MH],mapTemp:[Math.round(PX)-RB,Math.round(PY)-RB,2*RB,2*RB]},el=id=>document.getElementById(id);
  // 해안선 아래까지 색이 이어지도록 육지 칸은 가장 가까운 바다 칸의 값으로 채운다.
  const near=Int32Array.from(pos),queue=[];
  for(let i=0;i<near.length;i++)if(near[i]>=0)queue.push(i);
  for(let q=0;q<queue.length;q++){const i=queue[q],c=i%MW;for(const j of [c?i-1:-1,c<MW-1?i+1:-1,i-MW,i+MW])if(j>=0&&j<near.length&&near[j]<0){near[j]=near[i];queue.push(j)}}
  // 해안선(Natural Earth)은 벡터로 그린다. 날짜변경선에서 잘린 변은 선을 긋지 않는다.
  const land=new Path2D(),coast=new Path2D(),seams=new Path2D();
  for(const {p,seam} of geo.land){
    const cut=new Set(seam);
    for(let i=0;i<p.length;i+=2){const x=p[i]/50,y=p[i+1]/50,n=i/2;
      n?land.lineTo(x,y):land.moveTo(x,y);
      if(n&&cut.has(n)){seams.moveTo(p[i-2]/50,p[i-1]/50);seams.lineTo(x,y)}
      n&&!cut.has(n)?coast.lineTo(x,y):coast.moveTo(x,y)}
    land.closePath();
  }
  function layer(id,fill){
    const [a,b,w,h]=BOX[id],c=document.createElement('canvas');c.width=w*SC;c.height=h*SC;
    const x=c.getContext('2d');x.setTransform(SC,0,0,SC,-a*SC,-b*SC);x.lineJoin='round';
    if(fill){x.fillStyle=x.strokeStyle=`rgb(${LAND})`;x.fill(land,'evenodd');x.lineWidth=.6;x.stroke(seams)}
    x.strokeStyle=`rgb(${COAST})`;x.lineWidth=.4;x.stroke(coast);return c;
  }
  for(const id in BOX){el(id).width=BOX[id][2]*SC;el(id).height=BOX[id][3]*SC}
  const TOP={mapIce:layer('mapIce',true),mapTemp:layer('mapTemp',false)};
  const small=document.createElement('canvas');small.width=MW;small.height=MH;
  const sx=small.getContext('2d'),im=sx.createImageData(MW,MH),out=new Uint32Array(im.data.buffer);
  // 얼음 경계: 농도 15% 등치선(marching squares)
  function edge(v){
    const f=i=>{const q=v[near[i]];return q===251?100:q*step>100?0:q*step},p=new Path2D(),L=15;
    for(let r=0;r<MH-1;r++)for(let c=0;c<MW-1;c++){
      const i=r*MW+c,a=f(i),b=f(i+1),d=f(i+MW+1),e=f(i+MW),A=a>=L,B=b>=L,C=d>=L,E=e>=L;
      if(A===B&&B===C&&C===E)continue;
      const x=c+.5,y=r+.5,t=(u,w)=>(L-u)/(w-u),q=[];
      if(A!==B)q.push([x+t(a,b),y]);if(B!==C)q.push([x+1,y+t(b,d)]);if(E!==C)q.push([x+t(e,d),y+1]);if(A!==E)q.push([x,y+t(a,e)]);
      // 네 변을 모두 지나면 A 쪽 모서리와 C 쪽 모서리를 따로 자른다.
      if(q.length===4)q.unshift(q.pop());
      for(let k=0;k<q.length;k+=2){p.moveTo(...q[k]);p.lineTo(...q[k+1])}
    }
    return p;
  }
  // 기온 지도: 5도 격자값을 위도·경도로 쌍선형 보간하기 위한 칸 번호와 가중치
  const TI=[],TN=[],TW=[],nLon=lons.length,lat0=lats[0],dLat=lats[1]-lat0,nLat=lats.length;
  const poleRow=dLat>0?nLat-1:0,ECC=.081816153;
  const K60=(()=>{const f=Math.PI/3,s=ECC*Math.sin(f);return Math.tan(Math.PI/4-f/2)/((1-s)/(1+s))**(ECC/2)/R60})();
  {const [a,b,w,h]=BOX.mapTemp;
  for(let r=b;r<b+h;r++)for(let c=a;c<a+w;c++){
    const dx=c+.5-PX,dy=r+.5-PY,t=Math.hypot(dx,dy)*K60;let f=Math.PI/2-2*Math.atan(t);
    for(let n=0;n<5;n++){const s=ECC*Math.sin(f);f=Math.PI/2-2*Math.atan(t*((1-s)/(1+s))**(ECC/2))}
    const lat=f*180/Math.PI,lon=(Math.atan2(dx,dy)*180/Math.PI-45+720)%360;
    const u=((lon-lons[0])/(lons[1]-lons[0])+nLon)%nLon,j=Math.floor(u)%nLon,fu=u-Math.floor(u),j2=(j+1)%nLon;
    const v=Math.max(0,Math.min(nLat-1,(lat-lat0)/dLat)),k=Math.min(nLat-2,Math.floor(v)),fv=v-k;
    TI.push(r*MW+c);TN.push(k*nLon+j,k*nLon+j2,(k+1)*nLon+j,(k+1)*nLon+j2);
    // 가장 북쪽 격자(87.5도)보다 위는 극점으로 갈수록 그 위도 평균에 가까워지게 한다.
    TW.push((1-fv)*(1-fu),(1-fv)*fu,fv*(1-fu),fv*fu,Math.max(0,Math.min(1,(lat-87.5)/2.5)));
  }}
  const ti=Int32Array.from(TI),tn=Int32Array.from(TN),tw=Float32Array.from(TW);
  function paint(id,draw){
    sx.putImageData(im,0,0);
    const x=el(id).getContext('2d'),[a,b,w,h]=BOX[id];
    x.setTransform(1,0,0,1,0,0);x.clearRect(0,0,w*SC,h*SC);x.save();x.setTransform(SC,0,0,SC,-a*SC,-b*SC);
    if(id==='mapTemp'){x.beginPath();x.arc(PX,PY,R60,0,7);x.clip()}
    x.imageSmoothingEnabled=true;x.imageSmoothingQuality='medium';x.drawImage(small,0,0);
    if(draw)draw(x);
    x.setTransform(1,0,0,1,0,0);x.drawImage(TOP[id],0,0);x.restore();
  }
  function cellAt(e){const r=e.currentTarget.getBoundingClientRect(),[a,b,mw,mh]=BOX[e.currentTarget.id],c=Math.floor((e.clientX-r.left)/r.width*mw),w=Math.floor((e.clientY-r.top)/r.height*mh);return c<0||w<0||c>=mw||w>=mh?-1:(w+b)*MW+c+a}
  return {
    nSea,edge,LIM,land:`rgb(${LAND})`,hole:`rgb(${HOLE})`,iceRamp:css(ICE),tempRamp:css(TMP),
    // v: 바다 칸별 농도(저장 간격 단위, 251 관측 공백, 255 결측), path: 함께 그릴 얼음 경계
    drawIce(v,path){
      for(let i=0;i<out.length;i++)out[i]=iceLut[v[near[i]]];
      paint('mapIce',x=>{x.strokeStyle='#f47230';x.lineWidth=.9;x.lineCap='round';x.stroke(path)});
    },
    // g: 5도 칸별 기온 편차(0.1°C 단위). 자료가 없으면 null
    drawTemp(g){
      if(!g)out.fill(HOLE32);
      else{
        let mean=0;for(let j=0;j<nLon;j++)mean+=g[poleRow*nLon+j]/nLon;
        for(let i=0;i<ti.length;i++){
          const n=i*4,w=i*5,p=tw[w+4];let v=g[tn[n]]*tw[w]+g[tn[n+1]]*tw[w+1]+g[tn[n+2]]*tw[w+2]+g[tn[n+3]]*tw[w+3];
          v+=(mean-v)*p;out[ti[i]]=tmpLut[Math.max(0,Math.min(LIM*20,Math.round(v+LIM*10)))];
        }
      }
      paint('mapTemp');
    },
    // 마우스 위치의 바다 칸 번호. 지도 밖은 null, 육지는 -1
    seaAt(e){const i=cellAt(e);return i<0?null:pos[i]},
    // 마우스 위치의 5도 칸 번호. 지도 밖은 null
    tempCellAt(e){const i=cellAt(e);return i<0||idx[i]===noCell?null:idx[i]}
  };
}
