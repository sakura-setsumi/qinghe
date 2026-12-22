# 分层发片生成：每侧一张由前到后放样的发面，外、中、内三层，各层切成若干发片
import numpy as np,json,base64,sys
B=np.load('body.npz');rng=np.random.default_rng(7)
def samp(p,I,n):
    t=p[I];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);k=rng.choice(len(I),n,p=a/a.sum());u,v=rng.random((2,n));w=u+v>1;u[w],v[w]=1-u[w],1-v[w]
    return t[k,0]+u[:,None]*(t[k,1]-t[k,0])+v[:,None]*(t[k,2]-t[k,0])
AX=.15
# 身体的径向轮廓 r(z,方位角)，方位角从正后方 0 到正前方 π，左右对称取大
NZ,NA=169,72;Z0,Z1=-2.6,1.9
def radial():
    P=np.concatenate([samp(B['face_p'],B['face_i'],500000),samp(B['top_p'],B['top_i'],400000)]+[samp(B[k+'_p'],B[k+'_i'],150000) for k in('sleeveL','sleeveR')])
    P=P[(P[:,2]>Z0)&(P[:,2]<Z1)]
    a=np.arctan2(abs(P[:,0]),P[:,1]-AX);r=np.hypot(P[:,0],P[:,1]-AX)
    g=np.zeros((NZ,NA));np.maximum.at(g,(((P[:,2]-Z0)/(Z1-Z0)*(NZ-1)).round().astype(int),(a/np.pi*(NA-1)).round().astype(int)),r)
    for _ in range(3):
        q=np.pad(g,1,mode='edge');n=np.stack([q[1+i:NZ+1+i,1+j:NA+1+j] for i in(-1,0,1) for j in(-1,0,1)]);g=np.where(g>0,g,n.max(0))
    for _ in range(4):
        q=np.pad(g,1,mode='edge');g=(4*g+q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:])/8
    return g
RG=radial()
def rad(z,a):
    i=np.clip((z-Z0)/(Z1-Z0)*(NZ-1),0,NZ-1.001);j=np.clip(a/np.pi*(NA-1),0,NA-1.001);i0,j0=i.astype(int),j.astype(int);u,v=i-i0,j-j0
    return (1-u)*((1-v)*RG[i0,j0]+v*RG[i0,j0+1])+u*((1-v)*RG[i0+1,j0]+v*RG[i0+1,j0+1])
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
under=lambda x,y,z:ease((z-1.62)/.40)*ease((y+.56)/.42)*(.070+.052*np.exp(-((x/.34)**2)))
C=np.array([0,.17,1.15]);E=np.array([.82,.93,.995])
E0=np.array([.735,.84,.995])
def push(P,clear):
    # 头顶按椭球推开，颈肩按径向轮廓推开
    q=(P-C)/E;k=np.linalg.norm(q,axis=-1);u=P/1;pad=under(*np.moveaxis((P-C)/np.maximum(k,1e-6)[...,None]+C,-1,0))
    need=(1+pad*.92+clear);w=ease((P[...,2]-.95)/.35);s=np.where(k<need,need/np.maximum(k,1e-6),1);s=1+(s-1)*w
    P=C+(P-C)*s[...,None]
    d=P[...,1]-AX;r=np.hypot(P[...,0],d);a=np.arctan2(abs(P[...,0]),d);nr=rad(P[...,2],a)+np.asarray(clear)*.9
    w=1-ease((P[...,2]-1.05)/.3);s=1+(np.where(r<nr,nr/np.maximum(r,1e-6),1)-1)*w
    P=P.copy();P[...,0]*=s;P[...,1]=AX+d*s
    return P
def spline(K,x,u):
    # 非均匀 Catmull-Rom（按 x 参数）；K[n,...]
    n=len(x);x=np.asarray(x,float);d=np.zeros_like(K);h=np.diff(x);sh=(-1,)+(1,)*(K.ndim-1);m=np.diff(K,axis=0)/h.reshape(sh)
    d[1:-1]=(m[:-1]*h[1:].reshape(sh)+m[1:]*h[:-1].reshape(sh))/(h[1:]+h[:-1]).reshape(sh);d[0]=1.5*m[0]-.5*d[1];d[-1]=1.5*m[-1]-.5*d[-2]
    i=np.clip(np.searchsorted(x,u,side='right')-1,0,n-2);t=((u-x[i])/h[i]).reshape((-1,)+(1,)*(K.ndim-1));hh=h[i].reshape(t.shape)
    return (2*t**3-3*t**2+1)*K[i]+(t**3-2*t**2+t)*hh*d[i]+(-2*t**3+3*t**2)*K[i+1]+(t**3-t**2)*hh*d[i+1]
exec(open(sys.argv[1],encoding='utf8').read())   # 走向：S（各导线的 s）、G（导线控制点）、FL（前搭发）
NS,NT=61,90
def sheet(Gd,Sd,clear,inset=0,lv=None):
    G=np.array(Gd,float);lv=np.arange(G.shape[1]) if lv is None else np.asarray(lv,float);t=np.linspace(0,lv[-1],NT)
    P=spline(np.moveaxis(G,1,0),lv,t)            # [t,guide,3]
    P=np.moveaxis(spline(np.moveaxis(P,1,0),Sd,np.linspace(Sd[0],Sd[-1],NS)),0,1) # [t,s,3]
    if inset:
        c=np.stack([0*P[...,0],np.full(P.shape[:2],.17),np.minimum(P[...,2],1.15)],-1);d=P-c;P=P-d/np.linalg.norm(d,axis=-1,keepdims=True)*inset
    # 脸侧前缘贴近皮肤；中缝处两侧都从头皮起，向外再蓬起
    clear=clear*(.55+.45*ease(np.linspace(Sd[0],Sd[-1],NS)/.22))[None]*(.58+.42*ease(np.linspace(0,1,NT)/.15))[:,None]
    for _ in range(14):
        P=push(P,clear);Q=P.copy()
        Q[1:-1]=.5*P[1:-1]+.25*(P[:-2]+P[2:]);R=Q.copy();R[2:,1:-1]=.6*Q[2:,1:-1]+.2*(Q[2:,:-2]+Q[2:,2:]);P=R
    P=push(P,clear*.8);lift=ease(np.linspace(0,1,NT)/.035)[:,None]
    q=(P-C)/E;k=np.linalg.norm(q,axis=-1);u=C+(P-C)/k[...,None];root=C+(P-C)*((1+under(*np.moveaxis(u,-1,0))*.98+.020)/k)[...,None]
    top=ease((P[...,2]-1.3)/.3)*(1-lift);return P+(root-P)*top[...,None]
def at(P,s,t):
    # P[t,s,3]，s、t 取 0..1，允许少量外插
    n,m=P.shape[:2];i=np.clip(t*(n-1),0,n-1.0001);j=s*(m-1);i0=i.astype(int);j0=np.clip(np.floor(j).astype(int),0,m-2);u=(i-i0)[...,None];v=(j-j0)[...,None]
    return (1-u)*((1-v)*P[i0,j0]+v*P[i0,j0+1])+u*((1-v)*P[i0+1,j0]+v*P[i0+1,j0+1])
# 中缝不走直线，左右两侧共用同一条曲线
part=lambda y:(.013*np.sin(7.3*y+.6)+.008*np.sin(17*y+2.1)+.005*np.sin(39*y))*ease((y+.62)/.12)
ROW,COL=30,5;U=np.linspace(-1,1,COL);cards=[];meta=[]
def card(P,side,s0,ws,t0,t1,off,kind,deep,wave=.0,tip=.45,bulge=.018,swell=.068,relief=.100,lo=0,hi=1,locks=8,gather=.62,phase=0,mess=0,even=False):
    # 杂乱用单独的随机源，不影响其他发片
    e1,e2,e3,e4=np.random.default_rng(5000+len(cards)).normal(size=4).clip(-1.8,1.8);mess=mess*float(ease((s0-.01)/.12))
    roll=rng.normal()*.012*float(ease(s0/.12));r=np.linspace(0,1,ROW);r=r if even else .66*r+.34*r*r
    # 每缕有自己的长短、弯度相位和收拢中心
    lockid=int(np.floor((s0+phase)*locks+.35*np.sin(7*s0+side)));key=(lockid+1)*12.9898+(3.1 if side<0 else 0);h=np.modf(np.sin(key)*43758.5453)[0];h2=np.modf(np.sin(key*2.7)*9631.77)[0]
    t1=t1*(1-.07*abs(h2)*(t1>.55));t=t0+(t1-t0)*r
    ph,ph2=rng.random(2)*2*np.pi
    grow=ease((t-.30)/.45)
    w=ws*(1-(1-tip)*ease((r-.45)/.55))*(.55+.45*ease(r/.18))
    c=s0+wave*grow*np.sin(2*np.pi*1.5*t+ph)+.35*wave*grow*np.sin(2*np.pi*3.1*t+ph2)
    # 同一缕的发片共用相位，形成成缕的缓波
    low=ease((t-.42)/.40)
    curl=2*np.pi*((2.15+.35*h2)*t+.40*h)+.8*s0;c=c+swell*low*(.45+.55*ease((t-.55)/.3))*np.sin(curl);c=c+((lockid+.5+.25*h2)/locks-phase-s0)*gather*ease((t-.50)/.48)
    # 每片各走各的：斜向漂移让发片互相交错，再加一道慢弯
    c=c+mess*(.034*e1*ease((t-.10)/.55)+.016*e2*np.sin(2*np.pi*(.8+.25*e3)*t+3*e4)*ease((t-.06)/.25))
    c=np.clip(c,lo+w*.92,hi-w*.92) if hi-lo>2*ws else c
    s=c[:,None]+w[:,None]*U[None];T=np.repeat(t[:,None],COL,1)
    X=at(P,s,T);e=.004;ds=at(P,s+e,T)-at(P,s-e,T);dt=at(P,s,np.minimum(T+e,1))-at(P,s,np.maximum(T-e,0))
    N=np.cross(dt,ds);N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9
    c0=np.stack([0*X[...,0],np.full(X.shape[:2],.17),np.minimum(X[...,2],1.15)],-1);N*=np.sign((N*(X-c0)).sum(-1,keepdims=True)+1e-9)
    o=(off*(.35+.65*ease(r/.12))+.5*wave*grow*np.sin(2*np.pi*1.2*t+ph2)+relief*low*(np.cos(curl)+.35)+.010*h*grow+mess*(.014*abs(e3)*ease((t-.08)/.25)+.012*e4*np.sin(2*np.pi*1.1*t+3*e1)*grow))[:,None]+(roll+mess*.016*e2)*ease(r/.25)[:,None]*U[None]-bulge*U[None]**2*(.4+.6*ease(r/.2))[:,None]
    o=o+.010*np.sin(2*np.pi*10.5*s0+1.7*np.sin(9*s0)+(.8 if side<0 else 0))*ease(r/.25)[:,None]
    X=X+N*o[...,None]
    # 头顶的每个顶点都留在头皮外面
    k=np.linalg.norm((X-C)/E,axis=-1);u=C+(X-C)/k[...,None];need=1+under(*np.moveaxis(u,-1,0))+.012+max(0,off)*.4
    X=np.where(((X[...,2]>1.25)&(k<need))[...,None],C+(X-C)*(need/k)[...,None],X)
    deep=min(1,deep*(.84+.26*h))
    if side<0:X=X*[-1,1,1]
    X[...,0]+=part(X[...,1])*(1-ease(t/.075))[:,None]
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X[:,COL//2],axis=0),axis=-1))]
    cards.append(X);meta.append((kind,deep,L/L[-1],L[-1]))
def skinpush(P,clear):
    d=P[...,1]-AX;r=np.hypot(P[...,0],d);nr=rad(P[...,2],np.arctan2(abs(P[...,0]),d))+clear;s=np.where(r<nr,nr/np.maximum(r,1e-6),1)
    P=P.copy();P[...,0]*=s;P[...,1]=AX+d*s;return P
# 单独一缕：沿控制点走，贴着皮肤外侧，末端收尖
def ribbon(ctrl,side,width,kind,deep,jit=.012,clear=.022,root=.45,tip=.35,bulge=.10):
    K=np.array(ctrl,float);g=np.linspace(0,1,len(K))[:,None];a,b=rng.normal(size=(2,3))*jit;K=K+a*g*(1-g)*3+b*g**1.5
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(K,axis=0),axis=1))];r=np.linspace(0,1,ROW);P=spline(K,L/L[-1],r)
    for _ in range(6):P=skinpush(P,clear);P[1:-1]=.5*P[1:-1]+.25*(P[:-2]+P[2:])
    P=skinpush(P,clear*.9);T=np.gradient(P,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)
    N=P-np.stack([0*P[:,0],np.full(ROW,.17),np.minimum(P[:,2],1.15)],1);N-=T*(N*T).sum(1,keepdims=True);N/=np.linalg.norm(N,axis=1,keepdims=True);A=np.cross(T,N)
    w=width*(root+(1-root)*ease(r/.25))*(1-(1-tip)*ease((r-.45)/.55))
    X=P[:,None]+A[:,None]*(w[:,None]*U[None])[...,None]-N[:,None]*(bulge*w[:,None]*U[None]**2)[...,None]
    if side<0:X=X*[-1,1,1]
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];cards.append(X);meta.append((kind,deep,L/L[-1],L[-1]))
FS0=samp(B['face_p'],B['face_i'],500000);FS0=FS0[(FS0[:,1]<-.15)&(FS0[:,2]>1.1)]
def front(x,z):
    p=FS0[(abs(FS0[:,0]-x)<.025)&(abs(FS0[:,2]-z)<.025)];return float(p[:,1].mean()) if len(p) else None
# 额头曲面的局部二次拟合，返回 y 和外法线
def skin(x,z,r=.09):
    p=FS0[(FS0[:,0]-x)**2+(FS0[:,2]-z)**2<r*r]
    if len(p)<40:return None
    q=lambda u,v:np.stack([1+0*u,u,v,u*u,u*v,v*v],-1);c=np.linalg.lstsq(q(p[:,0]-x,p[:,2]-z),p[:,1],rcond=None)[0]
    def f(X,Zz):
        u,v=X-x,Zz-z;n=np.stack([c[1]+2*c[3]*u+c[4]*v,-1+0*u,c[2]+c[4]*u+2*c[5]*v],-1);return q(u,v)@c,n/np.linalg.norm(n,axis=-1,keepdims=True)
    return f
def hair(K,n,side,width,kind,deep):
    r=np.linspace(0,1,ROW);L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(K,axis=0),axis=1))];P=spline(K,L/L[-1],r);N=spline(n,L/L[-1],r)
    T=np.gradient(P,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True);A=np.cross(T,N);A/=np.linalg.norm(A,axis=1,keepdims=True)
    X=P[:,None]+A[:,None]*((width*np.ones(ROW))[:,None]*U[None])[...,None]
    if side<0:X=X*[-1,1,1]
    cards.append(X);meta.append((kind,deep,r,1.))
TAPER=(.25+.75*ease(np.linspace(0,1,ROW)/.25))*(1-.35*ease((np.linspace(0,1,ROW)-.5)/.5))
# 翘起的碎发：从外层发面某处离开，向外拱起再落下；turn 让细片朝不同方向，轮廓上也看得见
def stray(P,side,s0,t0,t1,width,kind,deep,lift,drift,turn,fall=.5):
    u=np.linspace(0,1,9);a,b=rng.random(2);s=(s0+drift*u**1.4+.010*np.sin(2*np.pi*(1.1*u+a)))[:,None];t=(t0+(t1-t0)*u)[:,None];e=.004
    X=at(P,s,t)[:,0];ds=(at(P,s+e,t)-at(P,s-e,t))[:,0];dt=np.gradient(X,axis=0);N=np.cross(dt,ds);N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
    N*=np.sign((N*(X-np.stack([0*X[:,0],np.full(9,.17),np.minimum(X[:,2],1.15)],1))).sum(1,keepdims=True)+1e-9)
    X=X+N*(-.022+.034*ease(u/.22)+lift*((1-fall)*u**1.5+fall*np.sin(np.pi*.86*u)*(1+.3*np.sin(5*u+6*b))))[:,None]
    T=np.gradient(X,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True);A=np.cross(T,N);A/=np.linalg.norm(A,axis=1,keepdims=True)
    hair(X,np.cos(turn)*N+np.sin(turn)*A,side,width*TAPER,kind,deep)
build(globals())
P=np.array(cards,np.float32);print('发片',len(P),'顶点',P.shape[0]*ROW*COL,'三角形',len(P)*(ROW-1)*(COL-1)*2)
print('范围',P.reshape(-1,3).min(0).round(2),P.reshape(-1,3).max(0).round(2))
q=np.clip(np.round(P*8192),-32767,32767).astype('<i2').tobytes()
v=np.array([m[2] for m in meta]);m=np.array([[m[0],round(m[1]*255)] for m in meta],np.uint8)
blob=np.array([len(P),ROW,COL],'<u2').tobytes()+q+np.round(v*65535).astype('<u2').tobytes()+m.tobytes()
open(sys.argv[2],'w').write(base64.b64encode(blob).decode());print('数据KB',len(blob)*4//3//1024);np.save('cards.npy',P)
