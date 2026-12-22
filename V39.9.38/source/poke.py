# 头发穿进身体的比例：静止与各种摆动，照着着色器的公式算
import sys,numpy as np,base64
src=open('mkhair.py',encoding='utf8').read();src=src[:src.index("ease=lambda")];NAME=sys.argv[1];sys.argv=['x',NAME+'.py','x'];exec(src)
b=base64.b64decode(open(NAME+'.b64').read());n,R,Cn=np.frombuffer(b[:6],'<u2');k=int(n)*int(R)*int(Cn)
P=np.frombuffer(b[6:6+k*6],'<i2').reshape(n,R,Cn,3)/8192.;al=np.frombuffer(b[6+k*6:6+k*6+int(n)*int(R)*2],'<u2').reshape(n,R)/65535.;kd=np.frombuffer(b[6+k*6+int(n)*int(R)*2:],np.uint8).reshape(n,2)
outer=kd[:,1]>200;w=((np.arange(n)*.618034)%1)[:,None,None]
def swing(P,s):
    x,y,z=np.moveaxis(P,-1,0);s=np.array(s,float);hang=np.clip((.45-z)/2.5,0,1);free=np.maximum(hang*np.sqrt(hang),.16*(kd[:,0]>=8)[:,None,None]*al[:,:,None]**2)
    d=s*(.86+.28*w)[...,None]*np.ones(P.shape);r=np.stack([x,y-.15],-1);r/=np.linalg.norm(r,axis=-1,keepdims=True)
    d[...,:2]+=r*np.maximum(0,d[...,2:])*.6;p=np.minimum(0,(d[...,:2]*r).sum(-1,keepdims=True));d[...,:2]-=r*p*.92
    t=np.clip((.25-y)/.45,0,1);t=t*t*(3-2*t);d*=(free*(1-.65*t))[...,None];Q=P+d;Q[...,2]+=.18*(d[...,:2]**2).sum(-1);return Q
for name,s in(('静止',(0,0,0)),('奔跑',(0,.34,-.07)),('急转',(.25,.32,-.05)),('反向急转',(-.25,.32,-.05)),('急停',(0,-.27,.10)),('下落',(.05,0,.50)),('左右',(.35,0,0)),('右左',(-.35,0,0))):
    Q=swing(P,s)[outer];x,y,z=np.moveaxis(Q,-1,0);m=(z<.4)&(z>-2.4);d=np.hypot(x,y-AX)-rad(z,np.arctan2(abs(x),y-AX));print(name,'陷进身体超过 0.03 的点 %.2f%%'%(100*(d[m]<-.03).mean()),'最深 %.3f'%d[m].min())
