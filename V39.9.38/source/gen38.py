import sys
s=open('g_v39933.html',encoding='utf8',newline='').read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:90]);s=s.replace(a,b)
js=open('tress.js',encoding='utf8').read()
for p in sys.argv[3:]:exec(open(p,encoding='utf8').read())
r("const qhStrands271='","const qhTress='"+open(sys.argv[2]).read()+"'\nconst qhStrands271='")
r(" strands.castShadow=false\n"," strands.castShadow=false\n"+js)
r("   hairGeometry.setIndex(portrait?portraitIndex:gameIndex)\n   strands.visible=portrait\n","   hairGeometry.setIndex(plainIndex);strands.visible=false\n   swayTresses(time,idle*.055*turn)\n")
open(sys.argv[1],'w',encoding='utf8',newline='').write(s)
