 // V39.9.34 头发主体改为分层发片。每片 30 行 5 列，沿发流展开，发丝画在贴图上，边缘用多重采样过渡。
 // V39.9.35 脸周：右侧收到耳后露出耳垂，加鬓边碎发、额头两侧短发和发际线细绒发。
 // V39.9.36 颜色和光泽：中性黑底色、顺发丝的高光带、右后方逆光暖边，中缝两侧受光接平。
 // V39.9.37 发尾和摆动：发尾分层变薄、带缓弯，跑跳和转头时轻摆。
 // V39.9.38 背面发尾的缝隙收小：中层错开半缕，内侧垫长密发，领口两旁加长；发片交错、中缝微弯、加翘起的碎发，不再梳得一丝不乱。
 const tressMap=(()=>{
   const W=1280,H=1024,cell=128,px=new Float32Array(W*H*3)
   for(let i=0;i<px.length;i+=3){px[i]=.30;px[i+1]=.5}
   let seed=20260;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647}
   let extra=7331;const odd=()=>{extra=(extra*16807)%2147483647;return extra/2147483647}
   // 每列：发丝根数、铺满的宽度、最短长度、末端分成几缕、收拢程度、线宽
   const kinds=[[190,1,.80,5,.14,2.3],[190,1,.76,4,.18,2.3],[112,.96,.52,4,.70,2.1],[102,.94,.48,3,.74,2.1],[92,.92,.46,4,.76,2],[82,.92,.42,3,.80,2],[26,.86,.40,2,.65,1.7],[8,.60,.40,1,.40,1.5],[13,.80,.55,1,.80,1.9],[4,.90,.50,1,.45,2.7]]
   kinds.forEach(([count,span,short,tufts,gather,wide],k)=>{
     for(let n=0;n<count;n++){
       const layer=n/count,u=rnd(),x0=.5+span*(u-.5)*.94
       const tuft=(Math.floor(u*tufts)+.5+.35*(rnd()-.5))/tufts,x1=.5+span*(tuft-.5)*.86
       const end=short+(1-short)*Math.pow(rnd(),.8)*(1-.35*Math.abs(2*u-1)),phase=rnd()*6.283,sway=(.006+.012*rnd())*(k>5?2:1)
       const shade=.16+.42*layer+.24*rnd()+.18*(.5+.5*Math.sin(u*21+k*2.3)),id=rnd(),line=wide*(.65+.7*rnd()),pull=gather*(.55+.6*rnd())
       // 外层贴图里的发丝弯得更随意，少数几根斜着跨过去
       const loose=k>1&&k<8,bend=loose?.012+.030*odd():0,turn=6.283*odd(),cross=loose&&odd()<.10?.55*(odd()-.5):0
       for(let y=0;y<H*end;y++){
         const v=y/H,g=v*v*(3-2*v),x=(x0+(x1-x0)*pull*g+sway*Math.sin(phase+v*(5+6*id))+(bend*Math.sin(turn+v*(3+5*shade))+cross*(v-.2))*Math.min(1,v*5))*cell
         const half=line*(1-.62*Math.max(0,(v-end+.30)/.30))*(k>7?Math.min(1,.35+5*v):1)
         for(let i=Math.max(0,Math.floor(x-half-1));i<=Math.min(cell-1,Math.ceil(x+half+1));i++){
           const d=Math.abs(i+.5-x),c=Math.min(1,Math.max(0,half+.5-d));if(!c)continue
           const o=(y*W+k*cell+i)*3,round=1-.42*(d/(half+.5))**2
           px[o]+=(shade*round-px[o])*c;px[o+1]+=(id-px[o+1])*c;px[o+2]=Math.max(px[o+2],c)
         }
       }
     }
   })
   const canvas=document.createElement('canvas');canvas.width=W;canvas.height=H
   const pen=canvas.getContext('2d'),image=pen.createImageData(W,H)
   for(let i=0;i<W*H;i++){for(let j=0;j<3;j++)image.data[i*4+j]=255*px[i*3+j];image.data[i*4+3]=255}
   pen.putImageData(image,0,0)
   const map=new to(canvas);map.flipY=false;map.anisotropy=8;return map
 })()
 const hairSway={hairMid:{value:yn()},hairTip:{value:yn()},hairGust:{value:yn()}}
 // 发梢惯性：取后脑和头心两点的世界速度，用中段、末端两级弹簧算出滞后，换算成头部坐标里的偏移。
 const swayTresses=(()=>{
   const back=yn(),core=yn(),lastBack=yn(),lastCore=yn(),pull=yn(),axis=yn(),midSpeed=yn(),tipSpeed=yn()
   const mid=hairSway.hairMid.value,tip=hairSway.hairTip.value,gust=hairSway.hairGust.value
   const spring=(at,speed,rate,damp,dt)=>{
     for(const k of ['x','y','z']){speed[k]+=(rate*rate*(pull[k]-at[k])-2*damp*rate*speed[k])*dt;at[k]+=speed[k]*dt}
   }
   let before=-1
   return (time,twist)=>{
     const dt=time-before;before=time
     frame.updateWorldMatrix(true,false)
     const m=frame.matrixWorld,e=m.elements
     lastBack.copy(back);lastCore.copy(core);back.set(0,1,-.3).applyMatrix4(m);core.set(0,.1,-.3).applyMatrix4(m)
     gust.x=time;gust.z=-twist
     if(!(dt>0&&dt<.12)||core.distanceTo(lastCore)>25*dt)return
     // 头心速度管跑跳，后脑相对头心的速度管转身。
     back.sub(core);lastBack.sub(lastCore)
     const flow=lastBack.sub(back).multiplyScalar(6).add(lastCore).sub(core).divideScalar(dt)
     back.add(core)
     ;['x','y','z'].forEach((k,i)=>{
       axis.set(e[i*4],e[i*4+1],e[i*4+2]).normalize()
       pull[k]=.072*flow.dot(axis)-1.0*(axis.y-(i===2?1:0))
     })
     const size=pull.length();pull.multiplyScalar(1/(1+size/.75))
     gust.y=.010+.034*Math.min(1,size/.45)
     const n=Math.ceil(dt/.009)
     for(let i=0;i<n;i++){spring(mid,midSpeed,13,.55,dt/n);spring(tip,tipSpeed,8,.42,dt/n)}
   }
 })()
 const tresses=(()=>{
   const data=decode(qhTress),[count,rows,cols]=new Uint16Array(data.buffer,0,3),n=count*rows*cols
   const xyz=Float32Array.from(new Int16Array(data.buffer,6,n*3),x=>x/8192),along=new Uint16Array(data.buffer.slice(6+n*6,6+n*6+count*rows*2)),kind=data.subarray(6+n*6+count*rows*2)
   const lock=new Float32Array(n*4),flow=new Float32Array(n*3),normal=new Float32Array(n*3),index=new Uint32Array(count*(rows-1)*(cols-1)*6)
   const at=(c,j,k)=>(c*rows+Math.max(0,Math.min(rows-1,j)))*cols+Math.max(0,Math.min(cols-1,k))
   let m=0
   for(let c=0;c<count;c++)for(let j=0;j<rows;j++)for(let k=0;k<cols;k++){
     const i=at(c,j,k),a=at(c,j-1,k)*3,b=at(c,j+1,k)*3,l=at(c,j,k-1)*3,r=at(c,j,k+1)*3
     const T=[0,1,2].map(h=>xyz[b+h]-xyz[a+h]),A=[0,1,2].map(h=>xyz[r+h]-xyz[l+h]),tl=Math.hypot(...T)||1
     let N=[T[1]*A[2]-T[2]*A[1],T[2]*A[0]-T[0]*A[2],T[0]*A[1]-T[1]*A[0]];const x=xyz[i*3],y=xyz[i*3+1]-.17,z=Math.max(0,xyz[i*3+2]-1.15)
     const s=(N[0]*x+N[1]*y+N[2]*z<0?-1:1)/(Math.hypot(...N)||1)
     // 法线向整体曲面靠拢，发片之间的受光连成一体；中缝附近靠得更近，两侧明暗才接得上。
     const R=Math.hypot(x,y,z)||1,own=(kind[c*2]>6?.2:.55)*Math.min(1,.12+3.2*Math.abs(x));N=N.map((h,q)=>own*h*s+(1-own)*[x,y,z][q]/R);const nl=Math.hypot(...N)
     for(let h=0;h<3;h++){flow[i*3+h]=T[h]/tl;normal[i*3+h]=N[h]/nl}
     lock[i*4]=(kind[c*2]+.035+.93*k/(cols-1))/10;lock[i*4+1]=.004+.992*along[c*rows+j]/65535;lock[i*4+2]=kind[c*2+1]/255;lock[i*4+3]=(c*.618034)%1
     // 左右两侧的发片互为镜像，按外法线统一三角形朝向。
     if(j&&k){const p=at(c,j-1,k-1),q=at(c,j-1,k),u=at(c,j,k-1);index.set(s>0?[p,u,q,q,u,i]:[p,q,u,q,i,u],m);m+=6}
   }
   const g=new Ge
   g.setAttribute('position',new Re(xyz,3));g.setAttribute('normal',new Re(normal,3))
   g.setAttribute('flow',new Re(flow,3));g.setAttribute('lock',new Re(lock,4));g.setIndex(new Re(index,1))
   // 自定义混合只让画布保持不透明：颜色直接覆盖，透明度累加到 1，不透出网页底色。
   const cloth=new oo({color:0xffffff,roughness:1,side:Ye,alphaToCoverage:true,blending:5,blendSrc:201,blendDst:200,blendSrcAlpha:201,blendDstAlpha:201})
   cloth.onBeforeCompile=shader=>{
     shader.uniforms.tressMap={value:tressMap};shader.uniforms.portraitLight=portraitLight;shader.uniforms.nightTone=nightTone
     Object.assign(shader.uniforms,hairSway)
     shader.vertexShader='uniform vec3 hairMid, hairTip, hairGust; attribute vec3 flow; attribute vec4 lock; varying vec3 fiber; varying vec4 tress; varying float crownZ;\n'+shader.vertexShader.replace('#include <begin_vertex>',`#include <begin_vertex>
     fiber=normalMatrix*flow;tress=lock;crownZ=position.z;
     // 耳下的头发越往下越自由，脸边碎发只轻轻动。
     float hang=clamp((.45-position.z)/2.5,0.,1.),free=max(hang*sqrt(hang),.16*step(.79,lock.x)*lock.y*lock.y);
     vec3 swing=mix(hairMid,hairTip,free)*(.86+.28*lock.w);
     swing.xy+=hairGust.z*vec2(position.y,-position.x);
     swing.xy+=hairGust.y*vec2(sin(hairGust.x*(1.6+80.*(hairGust.y-.010))+lock.w*6.3+position.z*1.7),.7*cos(hairGust.x*(1.3+70.*(hairGust.y-.010))+lock.w*9.+position.z*1.4));
     // 腾空下落时向外散开；压向身体的部分挡掉，胸前的发束少动。
     vec2 ring=normalize(position.xy-vec2(0.,.15)+1e-4);
     swing.xy+=ring*max(0.,swing.z)*.6;
     swing.xy-=ring*min(0.,dot(swing.xy,ring))*.92;
     swing*=free*mix(1.,.35,smoothstep(.25,-.20,position.y));
     transformed+=swing;transformed.z+=.18*dot(swing.xy,swing.xy);`)
     shader.fragmentShader='uniform sampler2D tressMap; uniform float portraitLight, nightTone; varying vec3 fiber; varying vec4 tress; varying float crownZ;\n'+shader.fragmentShader
     .replace('#include <color_fragment>',`#include <color_fragment>
     vec3 hair=texture2D(tressMap,tress.xy).rgb;
     vec2 texel=max(abs(dFdx(tress.xy)),abs(dFdy(tress.xy)))*vec2(1280.,1024.);
     float level=max(0.,log2(max(max(texel.x,texel.y),1.)));
     float cover=hair.b*(1.+.28*level);
     // 单根碎发和细绒发按实际粗细变淡，不加粗；细绒发两头渐隐。
     float loose=step(.7,tress.x),down=step(.9,tress.x);
     cover=mix(clamp((cover-.44)/max(1.6*fwidth(cover),.34)+.5,0.,1.),min(1.,hair.b*mix(1.5,1.25,down)),loose);
     cover*=mix(1.,smoothstep(0.,.30,tress.y)*(1.-smoothstep(.62,1.,tress.y)),down);
     // 侧对镜头的发片只剩一线，提前隐去，避免轮廓上出现断续的点。
     vec3 sheet=normalize(cross(dFdx(vViewPosition),dFdy(vViewPosition)));
     cover*=smoothstep(.03,.17,abs(dot(sheet,normalize(vViewPosition))));
     diffuseColor.a=cover;
     float strand=hair.r*tress.z;
     diffuseColor.rgb=vec3(.0205,.0207,.0232)*(.12+1.45*strand)*(.88+.24*tress.w);`)
     .replace('#include <alphatest_fragment>','if(diffuseColor.a<.02)discard;')
     .replace('#include <colorspace_fragment>',`
     // 黑发不跟着环境光偏色：保留两成环境色，其余归到略冷的中性黑。
     float ink=dot(gl_FragColor.rgb,vec3(.2126,.7152,.0722));
     gl_FragColor.rgb=mix(ink*vec3(.97,.99,1.08),gl_FragColor.rgb,.20);
     // 沿发丝方向计算两层条状反光，左上方主光；发根处收掉，中缝两侧不出现亮度差。
     vec3 along=normalize(fiber),eye=normalize(vViewPosition),up=normalize(normal);
     vec3 key=normalize(vec3(-.30,.62,.72)),mid=normalize(key+eye);
     float slip=.30*(hair.g-.5)+.22*(tress.w-.5);
     float a=dot(normalize(along+up*(slip-.06)),mid),b=dot(normalize(along+up*(slip+.13)),mid);
     float glow=pow(max(0.,1.-a*a),48.),wide=pow(max(0.,1.-b*b),13.);
     float facing=smoothstep(-.15,.55,dot(up,key)),root=mix(1.,smoothstep(.015,.16,tress.y),smoothstep(1.55,1.95,crownZ));
     float streak=.30+1.6*hair.g*hair.g;
     gl_FragColor.rgb+=(vec3(.138,.135,.139)*glow*streak+vec3(.021,.0200,.0205)*wide)*facing*root*strand*mix(.50,1.,portraitLight)*mix(1.,mix(.55,.45,portraitLight),nightTone);
     // 逆光暖边：光从后侧过来时，轮廓上的发丝透出暖色。特写用固定的右后方光，平时跟随太阳。
     vec3 rear=normalize(vec3(.72,.50,-.48));
     #if NUM_DIR_LIGHTS > 0
     rear=mix(directionalLights[0].direction,rear,portraitLight);
     #endif
     float edge=pow(1.-clamp(dot(up,eye),0.,1.),3.6)*smoothstep(.60,.86,tress.z)*mix(.22,1.,smoothstep(.55,1.30,crownZ))*mix(1.,smoothstep(.06,.30,tress.y),smoothstep(1.55,1.95,crownZ));
     // 只照朝外的一面，从里侧看到的头发不亮边。
     if(!gl_FrontFacing)edge=0.;
     float behind=smoothstep(.05,.85,dot(up,normalize(rear)))*mix(smoothstep(.35,-.35,rear.z),1.,portraitLight);
     gl_FragColor.rgb+=vec3(.340,.190,.118)*edge*behind*(.10+2.3*hair.g*hair.g)*(.25+1.2*strand)*mix(1.,.25,nightTone);
     #include <colorspace_fragment>`)
   }
   const mesh=new Ie(g,cloth);mesh.name='青禾 · 发片';mesh.castShadow=true;mesh.frustumCulled=false;frame.add(mesh)
   return mesh
 })()
 // 旧发束暂时保留在网格里不绘制，四步都定稿后再清理。
 const plainIndex=new Re(gameIndex.array.filter((v,i,all)=>{const f=all[i-i%3];return f<hairStart||f>=49092}),1)
