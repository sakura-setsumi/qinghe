// anim.cjs 文件 前缀 场景：连续动作抽帧，并记录弹簧数值
const {open,save,fs}=require('./lib.cjs')
const [file,name,mode]=process.argv.slice(2),pi=Math.PI
const S={
 runside:{yaw:pi/2,keys:{KeyW:true},at:[4,10,16,22,26,34],off:99},
 runback:{yaw:.35,keys:{KeyW:true},at:[4,10,16,22,26,34],off:99},
 runfront:{yaw:pi-.6,keys:{KeyW:true},at:[4,10,16,22,26,34],off:99},
 stop:{yaw:pi/2,keys:{KeyW:true},at:[8,12,18,30,60,120],off:9},
 idle:{yaw:.5,keys:{},at:[2,40,80,120,160,200],off:999},
 jump:{yaw:.9,pre:'ws=.17',keys:{Space:true},at:[4,12,20,28,36,46],off:4},
 turn:{yaw:.5,keys:{KeyW:true},at:[8,11,14,17,20,24],off:99,spin:.09,from:7}}
;(async()=>{const {browser,page,errors}=await open(file,{width:700,height:700},1)
 try{const s=S[mode]
 const r=await page.evaluate(s=>{const out=[],log=[]
  const pose=()=>dbg(`orbitCamera.yaw=${s.yaw};orbitCamera.pitch=0;_c=-.02;orbitCamera.zoom=${s.zoom||1.15}`)
  dbg('Si={}');dbg(`orbitCamera.yaw=${s.yaw}`);pose();step(50);dbg('Eh(starts[0])');step(3);dbg('wn=8')
  step(20);let mesh;dbg('$n').traverse(o=>{if(o.name==='青禾 · 发片')mesh=o})
  dbg('Object.assign(Si,'+JSON.stringify(s.keys)+')')
  if(s.pre)dbg(s.pre)
  for(let i=1;i<=s.at[s.at.length-1];i++){
   if(i===s.off)dbg('Si={}')
   if(s.spin&&i>s.from)dbg('Zi+='+s.spin)
   pose();window.DRAW=s.at.includes(i);step(1)
   if(window.DRAW){out.push(dbg('Ti.domElement').toDataURL());const z={value:{x:0,y:0,z:0}},u={hairTip:z,hairGust:z,...dbg('Ti').properties.get(mesh.material).uniforms};const p=mesh.parent.localToWorld(mesh.position.clone())
    log.push(i+' 位置'+[p.x,p.y,p.z].map(v=>v.toFixed(2))+' 末端'+['x','y','z'].map(k=>u.hairTip.value[k].toFixed(2))+' 阵风'+u.hairGust.value.y.toFixed(3))}
   window.DRAW=false}
  return {out,log}},s)
 r.out.forEach((u,i)=>save(`out/${name}_${mode}${i}.png`,u));console.log(mode,'错误:',JSON.stringify([...new Set(errors)].slice(0,3)));console.log(r.log.join('\n'))
 }finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1})
