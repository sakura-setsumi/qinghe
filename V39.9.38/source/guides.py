S=[0,.18,.36,.55,.76,1]
G=[
 [(.000,-.668,1.740),(.350,-.700,1.55),(.480,-.640,1.24),(.580,-.590,.90),(.680,-.330,.50),(.745,.050,.00),(.770,.640,-.60),(.700,.990,-1.20),(.620,1.080,-1.75)],
 [(.000,-.46,2.02),(.50,-.53,1.71),(.745,-.40,1.29),(.870,-.22,.92),(.930,.03,.50),(.930,.28,.00),(.930,.74,-.60),(.850,1.03,-1.18),(.720,1.12,-1.86)],
 [(.000,-.14,2.22),(.59,-.05,1.89),(.895,.13,1.34),(.985,.28,.93),(1.01,.46,.50),(.990,.62,.00),(.975,.94,-.60),(.880,1.14,-1.20),(.710,1.19,-2.06)],
 [(.000,.18,2.28),(.56,.42,1.95),(.825,.53,1.37),(.885,.70,.93),(.880,.86,.50),(.850,.95,.00),(.800,1.09,-.60),(.720,1.21,-1.22),(.560,1.24,-2.28)],
 [(.000,.48,2.22),(.37,.80,1.92),(.55,.99,1.37),(.59,1.11,.93),(.58,1.15,.50),(.54,1.15,.00),(.50,1.18,-.60),(.44,1.26,-1.24),(.34,1.28,-2.48)],
 [(.0,.62,2.16),(.0,.96,1.88),(.0,1.17,1.37),(.0,1.24,.93),(.0,1.25,.50),(.0,1.21,.00),(.0,1.20,-.60),(.0,1.27,-1.26),(.0,1.29,-2.56)]]
FS=[0,.5,1]
FL=[
 [(.000,-.63,1.79),(.39,-.67,1.60),(.54,-.60,1.26),(.65,-.50,.90),(.755,-.28,.50),(.790,-.20,.00),(.760,-.50,-.55),(.70,-.86,-1.05),(.61,-1.04,-1.50)],
 [(.000,-.52,1.96),(.47,-.56,1.71),(.69,-.45,1.29),(.80,-.30,.92),(.860,-.11,.50),(.870,-.06,.00),(.840,-.40,-.55),(.77,-.79,-1.05),(.67,-.98,-1.62)],
 [(.000,-.38,2.08),(.55,-.40,1.79),(.81,-.22,1.33),(.92,-.05,.93),(.950,.10,.50),(.930,.08,.00),(.910,-.28,-.58),(.85,-.68,-1.05),(.74,-.90,-1.52)]]
# 右侧收到耳后：上半只耳朵盖住，耳垂露在外面。LR 是各控制点的层级
LR=[0,1,2,2.8,3.3,3.75,4.2,5,6,7,8]
_G=np.array(G,float);GR=np.moveaxis(spline(np.moveaxis(_G,1,0),np.arange(9),np.array(LR,float)),0,1)
GR[0]=[(.000,-.668,1.740),(.350,-.700,1.55),(.485,-.638,1.24),(.575,-.540,1.035),(.715,-.310,.870),(.855,.000,.745),(.885,.300,.570),(.840,.500,.00),(.790,.810,-.60),(.700,1.000,-1.20),(.620,1.080,-1.75)]
GR[1]=[(.000,-.46,2.02),(.50,-.53,1.71),(.748,-.390,1.29),(.845,-.225,1.045),(.915,.000,.865),(.950,.215,.700),(.955,.420,.510),(.935,.580,.00),(.925,.86,-.60),(.850,1.05,-1.18),(.720,1.12,-1.86)]
GR[2,5]=(1.00,.415,.70);GR[2,6]=(1.010,.540,.48);GR[2,7]=(.990,.68,.00);GR[2,8]=(.970,.96,-.60)
# 鬓边碎发：根藏在前缘下面，到眼尾附近才散出来
# NEAR 贴着前缘走，SAG 垂得最低；碎发在两者之间插值，越靠前缘越密
NEAR=[(.515,-.600,1.24),(.590,-.525,1.03),(.705,-.330,.865),(.800,-.140,.770),(.845,-.010,.690),(.850,.060,.56),(.820,.070,.40)]
SAG=[(.500,-.640,1.22),(.545,-.620,1.02),(.615,-.545,.82),(.695,-.400,.650),(.745,-.250,.500),(.755,-.170,.36),(.725,-.170,.22)]
CHEEK=[(.505,-.620,1.34),(.505,-.660,1.14),(.520,-.670,.94),(.570,-.610,.72),(.610,-.530,.52),(.600,-.500,.36)]
LEFT=[(.490,-.630,1.24),(.545,-.612,1.05),(.582,-.580,.90),(.630,-.470,.70),(.670,-.355,.52),(.690,-.265,.36)]
EDGE=[(.09,-.665,1.735),(.25,-.735,1.61),(.38,-.715,1.42),(.470,-.675,1.20),(.530,-.640,1.00),(.575,-.590,.82)]
def cut(path,f0,f1,n=7):
    K=np.array(path,float);L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(K,axis=0),axis=1))];return spline(K,L/L[-1],np.linspace(f0,f1,n))
def wisps(g):
    ribbon=g['ribbon'];rng=g['rng'];front=g['front'];un=lambda a,b:a+(b-a)*rng.random()
    def spray(path,side,n,w,far,spread,f=(.62,1.)):
        for i in range(n):
            K=cut(path,0,un(*f));o=rng.normal(size=3)*spread*np.array([.35,1,.25]);K=K+o*np.linspace(.25,1,len(K))[:,None]
            ribbon(K,side,un(*w),7 if rng.random()<.3 else 8,un(.80,1.),jit=far,clear=un(.012,.034),root=.8,tip=.25)
    # 从太阳穴斜扫到耳前，末端再垂下
    for i in range(30):
        u=((i+rng.random())/30)**1.7;p=(1-u)*np.array(NEAR)+u*np.array(SAG);spray(p,1,1,(.007,.021),.014,.018,(.60,1.))
    spray(CHEEK,-1,10,(.007,.020),.010,.030,(.50,1.));spray(LEFT,-1,14,(.007,.020),.010,.022,(.45,1.))
    # 前缘上散开的短发丝，打破一刀切的边
    for side in(1,-1):
        for i in range(26):
            f=(i+rng.random())/26*(.56 if side>0 else .66);K=cut(EDGE,f,min(1,f+un(.16,.34)));u=np.linspace(0,1,len(K))[:,None]
            K=K+np.array([.030,.022,.020])*(1-u)**2+np.array([-.030,-.006,-.018])*un(.1,1.3)*np.sin(np.pi*.75*u)
            ribbon(K,side,un(.012,.026),9,un(.8,1.),jit=.004,clear=un(.008,.022),root=.9,tip=.3)
    # 发际线细绒发：根藏在头发下面，细尖沿额头曲面伸出来，长短不一
    for i in range(80):
        x=(i+rng.random())/80*1.0-.50;a=abs(x);z=1.655-.10*a-.72*x*x+.020-.062*rng.random()**1.3;f=g['skin'](a,z)
        if f is None:continue
        o=min(1,a/.30);dx,dz=.10+.80*o+.22*rng.normal(),1-.45*o;L=un(.09,.15)/np.hypot(dx,dz);t=np.linspace(1,0,7);px=a-dx*L*t+.022*rng.normal()*t*(1-t);pz=z+dz*L*t
        y,n=f(px,pz);g['hair'](np.stack([px,y,pz],1)+n*(.004+.012*t)[:,None],n,1 if x>0 else -1,un(.005,.011),8,un(.75,.95))
def build(g):
    card=g['card'];sheet=g['sheet'];rng=g['rng']
    out=sheet(G,S,.085);mid=sheet(G,S,.05,.045);inn=sheet(G,S,.018,.085);fl=sheet(FL,FS,.09);fi=sheet(FL,FS,.055,.04)
    # 脸侧的头发只到下颌，往后逐渐变长
    def reach(s,a,b):
        f=float(ease((s-.03)/.22));u=rng.random();return (1-f)*(.60+.20*u)+f*(a+(b-a)*u**.9)
    R=[sheet(GR,S,c,i,LR) for c,i in((.085,0),(.05,.045),(.018,.085))];Lft=(out,mid,inn)
    for side in(1,-1):
        out,mid,inn=R if side>0 else Lft
        for i in range(6):s=-.012+.055*rng.random();card(out,side,s,.015,.0,reach(max(s,0),.72,1.),.004+.016*rng.random(),8,.95,wave=.012,lo=-.04,tip=.4)
        # 内层密发只铺到肩下，长短错开；越往下越薄
        n=12
        for i in range(n):
            s=.05+.95*(i+.5)/n;card(inn,side,s,.100,.04,min(.93,reach(s,.84,.93)),0,i%2,.30,tip=.60,bulge=0,lo=.05,hi=1.06,swell=.026,relief=.040,gather=.15)
        n=28
        for i in range(n):s=(i+rng.random())/n;card(mid,side,s,.056,.02,reach(s,.72,.96),.006+.012*rng.random(),2+i%2,.62,wave=.010,hi=1.05,tip=.42,gather=.40,phase=.0625,mess=1.2)
        # 前缘内侧垫两片密发，发丝之间不透出皮肤
        for i in range(3):card(mid,side,.02+.035*i,.034,.01,.66+.10*rng.random(),-.004,i%2,.55,wave=.004,lo=-.006,tip=.5,swell=.018,relief=.026,gather=0)
        n=50
        for i in range(n):s=(i+rng.random())/n;card(out,side,s,.039,0,reach(s,.68,1.),.004+.026*rng.random(),2+i%4,.86+.14*rng.random(),wave=.010,lo=-.018,hi=1.04,tip=.34,gather=.44,mess=1.9)
        for i in range(20):s=rng.random();card(out,side,s,.026,.02,reach(s,.62,1.),.030+.018*rng.random(),6,1,wave=.030,hi=1.03,tip=.24,gather=.25,mess=2.0)
        for i in range(10):s=rng.random();card(out,side,s,.018,.05,reach(s,.60,1.),.030+.02*rng.random(),7,1,wave=.040,hi=1.02,gather=.10,mess=2.4)
        if side<0:
            for i in range(4):card(fi,side,.12+.88*(i+.5)/4,.17,.05,.78+.10*rng.random(),0,i%2,.42,tip=.30,bulge=0,lo=.08,swell=.06,relief=.040,locks=3)
            for i in range(14):card(fl,side,(i+rng.random())/14,.105,0,.62+.37*rng.random(),.02*rng.random(),2+i%4,.9,wave=.04,tip=.24,swell=.10,locks=3,mess=1.5,even=True)
            for i in range(6):card(fl,side,rng.random(),.07,.02,.66+.33*rng.random(),.03,6+i%2,1,wave=.06,tip=.24,swell=.10,locks=3,gather=.2,mess=2,even=True)
    # 脸周发丝用固定的随机起点，改动发尾时不受影响
    rng.bit_generator.state={'bit_generator': 'PCG64', 'state': {'state': 302141637430364560389198126998634384378, 'inc': 261136684632268670825940853076396136793}, 'has_uint32': 0, 'uinteger': 0}
    wisps(g)
    # 背面垫一层更长的密发，与外层错开半缕，缕与缕之间看到的是头发
    for side in(1,-1):
        out,mid,inn=R if side>0 else Lft
        for i in range(16):
            s=.28+.74*(i+.3+.4*rng.random())/16;card(mid,side,s,.060,.10,.86+.11*rng.random(),-.004,i%2,.52,wave=.012,hi=1.05,tip=.42,bulge=.006,swell=.055,relief=.070,gather=.30,phase=.0625)
        # 领口两旁的内层加长，盖住脖子后面露出的背景
        for i in range(6):card(inn,side,.05+.40*(i+.5)/6,.055,.06,.84+.07*rng.random(),0,i%2,.30,tip=.75,bulge=0,lo=.02,swell=.02,relief=.03,gather=.08)
    # 翘起和散开的碎发：头顶短、两侧长、发梢最散
    stray=g['stray'];un=lambda a,b:a+(b-a)*rng.random();ribbon=g['ribbon'];at=g['at'];C,E=g['C'],g['E']
    for side in(1,-1):
        P=R[0] if side>0 else Lft[0]
        for i in range(22):
            s=.06+.94*(i+rng.random())/22;t=un(.0,.16);stray(P,side,s,t,t+un(.12,.30),un(.010,.017) if i%3 else un(.034,.055),8 if i%3 else 7,un(.7,1),un(.060,.190),un(-.13,.13),un(-1.3,1.3),un(0,.5))
        for i in range(30):
            s=.05+.95*(i+rng.random())/30;t=un(.12,.50);stray(P,side,s,t,t+un(.26,.46),un(.012,.020) if i%3 else un(.040,.070),8 if i%3 else 7,un(.7,1),un(.070,.200),un(-.12,.12),un(-1.3,1.3),un(.05,.75))
        for i in range(14):
            s=.06+.94*(i+rng.random())/14;t=un(.50,.68);stray(P,side,s,t,un(.86,1),un(.012,.020) if i%2 else un(.040,.065),8 if i%2 else 7,un(.7,1),un(.070,.180),un(-.13,.13),un(-1.3,1.3),un(.1,.6))
        # 跨过中缝搭到另一侧的几根
        Q=Lft[0] if side>0 else R[0]
        for i in range(7):
            s=.10+.62*(i+rng.random())/7;d=un(-.05,.07);a=at(P,np.full((4,1),s),np.linspace(un(.03,.09),.008,4)[:,None])[:,0];b=at(Q,np.linspace(s,s+d,5)[:,None],np.linspace(.012,un(.07,.17),5)[:,None])[:,0]*[-1,1,1]
            K=np.concatenate([a,b]);K[1:-1]=.5*K[1:-1]+.25*(K[:-2]+K[2:]);n=(K-C)/E**2;n/=np.linalg.norm(n,axis=1,keepdims=True);g['hair'](K+n*(-.016+.038*np.sin(np.pi*np.linspace(0,1,9))**.6*(.8+.6*rng.random()))[:,None],n,side,un(.007,.012)*g['TAPER'],8,un(.7,1))
    # 耳前垂到下颌的散发，左右不对称
    HR=SAG[1:]+[(.715,-.215,.02),(.680,-.300,-.18)];HL=CHEEK[1:]+[(.600,-.500,.12),(.625,-.560,-.16),(.590,-.640,-.45)]
    for i in range(7):ribbon(cut(HR,un(0,.12),un(.72,1),9),1,un(.010,.022),7 if i%3==0 else 8,un(.8,1),jit=.030,clear=un(.015,.05),root=.8,tip=.25)
    for i in range(7):ribbon(cut(HL,un(0,.15),un(.70,1),9),-1,un(.012,.026),7 if i%3==0 else 8,un(.8,1),jit=.036,clear=un(.015,.06),root=.8,tip=.25)
