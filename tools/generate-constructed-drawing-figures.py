"""Original solid-form teaching figures. Orthographic model, not anatomy scans.

Run: uv run --with pillow python tools/generate-constructed-drawing-figures.py
SVG and PNG share projected coordinates. Hidden sphere arcs use normal visibility.
"""
from pathlib import Path
from math import sin, cos, sqrt, pi, radians, atan2, acos
from html import escape
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / 'static/courses/geometry-form-and-pattern'
BG, INK, GUIDE, ACCENT, BLUE = '#fffdf7', '#283b49', '#a4adb1', '#b14e30', '#27788b'
try:
    FONT = ImageFont.truetype('DejaVuSans.ttf', 18)
except OSError:
    FONT = ImageFont.load_default(size=18)

class Plate:
    def __init__(self, name, title, w=480, h=440):
        self.name, self.w, self.h = name, w, h
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{escape(title)}</title><rect width="{w}" height="{h}" fill="{BG}"/>']
        self.im = Image.new('RGB', (w,h), BG)
        self.d = ImageDraw.Draw(self.im)
    def line(self, pts, color=INK, width=2, dash=False):
        if len(pts)<2: return
        s=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        self.svg.append(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{width}"'+(' stroke-dasharray="5 5"' if dash else '')+'/>')
        if dash:
            for a,b in zip(pts,pts[1:]):
                length=sqrt(sum((u-v)**2 for u,v in zip(a,b)))
                for k in range(0,int(length)+1,10):
                    lo=k/max(length,1); hi=min(k+5,length)/max(length,1)
                    self.d.line([tuple(u+(v-u)*lo for u,v in zip(a,b)),tuple(u+(v-u)*hi for u,v in zip(a,b))],fill=color,width=width)
        else: self.d.line(pts, fill=color, width=width)
    def poly(self, pts, fill='#e5e8e4', stroke=INK):
        s=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        self.svg.append(f'<polygon points="{s}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        self.d.polygon(pts,fill=fill);self.d.line(pts+[pts[0]],fill=stroke,width=2)
    def oval(self, x,y,rx,ry,color=INK):
        self.line([(x+rx*cos(t*pi/90),y+ry*sin(t*pi/90)) for t in range(181)],color)
    def text(self,x,y,s,color=INK):
        self.svg.append(f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="18" fill="{color}">{escape(s)}</text>')
        self.d.text((x,y-18),s,font=FONT,fill=color)
    def save(self):
        (OUT/(self.name+'.svg')).write_text(''.join(self.svg)+'</svg>',encoding='utf-8')
        self.im.save(OUT/(self.name+'.png'))

class View:
    def __init__(self,p,cx=240,cy=215,scale=105,yaw=30,pitch=12):
        self.p,self.cx,self.cy,self.scale=p,cx,cy,scale
        self.a,self.b=radians(yaw),radians(pitch)
    def rotate(self,q):
        x,y,z=q; X=cos(self.a)*x+sin(self.a)*z; Z=-sin(self.a)*x+cos(self.a)*z
        return X,cos(self.b)*y-sin(self.b)*Z,sin(self.b)*y+cos(self.b)*Z
    def xy(self,q):
        x,y,z=self.rotate(q);return self.cx+self.scale*x,self.cy-self.scale*y
    def path(self,pts,color=INK,dash=False,width=2):self.p.line([self.xy(q) for q in pts],color,width,dash)
    def poly(self,pts,fill='#e5e8e4',stroke=INK):self.p.poly([self.xy(q) for q in pts],fill,stroke)
    def sphere(self,c=(0,0,0),r=1,axes=True):
        x,y=self.xy(c);self.p.oval(x,y,r*self.scale,r*self.scale)
        if axes:
            for axis,color in [(0,ACCENT),(1,BLUE)]:
                for i in range(180):
                    ts=[i*2*pi/180,(i+1)*2*pi/180]
                    ns=[(0,sin(t),cos(t)) if axis==0 else (sin(t),0,cos(t)) for t in ts]
                    pts=[tuple(c[j]+r*n[j] for j in range(3)) for n in ns]
                    front=self.rotate(ns[0])[2]>=0
                    # Sparse rear segments distinguish hidden geometry without tiny dash resets.
                    if front or i%6<3:self.path(pts,color if front else GUIDE,width=2 if front else 1)
    def ring(self,c,u,v,r=1,color=BLUE,dash=False):
        pts=[tuple(c[j]+r*(u[j]*cos(t*pi/90)+v[j]*sin(t*pi/90)) for j in range(3)) for t in range(181)]
        self.path(pts,color,dash)
    def box(self,c=(0,0,0),size=(1,1,1),color=INK):
        pts=[tuple(c[j]+s[j]*size[j]/2 for j in range(3)) for s in [(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)]]
        for i,a in enumerate(pts):
            for b in pts[i+1:]:
                if sum(abs(u-v)>1e-8 for u,v in zip(a,b))==1:self.path([a,b],color)

def cylinder(v,a,b,r1=.25,r2=.2,color=INK):
    d=[b[i]-a[i] for i in range(3)]; length=sqrt(sum(x*x for x in d)); d=[x/length for x in d]
    aux=(0,1,0) if abs(d[1])<.9 else (1,0,0)
    u=(d[1]*aux[2]-d[2]*aux[1],d[2]*aux[0]-d[0]*aux[2],d[0]*aux[1]-d[1]*aux[0]); mag=sqrt(sum(x*x for x in u));u=tuple(x/mag for x in u)
    w=(d[1]*u[2]-d[2]*u[1],d[2]*u[0]-d[0]*u[2],d[0]*u[1]-d[1]*u[0])
    for t in (0,.5,1):
        c=tuple(a[j]+t*(b[j]-a[j]) for j in range(3));r=r1+t*(r2-r1)
        v.ring(c,u,w,r,GUIDE if t==.5 else color)
    # Exact orthographic frustum silhouettes: (radial_normal - slope*axis)
    # is perpendicular to the viewing direction. A nearly end-on cone can
    # have no visible side generator; in that case the cap supplies its outline.
    A,B=v.rotate(u)[2],v.rotate(w)[2]
    slope=(r2-r1)/length; rhs=slope*v.rotate(d)[2]; amplitude=sqrt(A*A+B*B)
    if amplitude>1e-10 and abs(rhs)<=amplitude:
        base=atan2(B,A); delta=acos(rhs/amplitude)
        for t in (base-delta,base+delta):
            n=tuple(u[j]*cos(t)+w[j]*sin(t) for j in range(3))
            assert abs(v.rotate(tuple(n[j]-slope*d[j] for j in range(3)))[2])<1e-9
            v.path([tuple(a[j]+r1*n[j] for j in range(3)),tuple(b[j]+r2*n[j] for j in range(3))],color)
    v.path([a,b],GUIDE,True)

for i,(yaw,pitch) in enumerate([(0,0),(35,18),(35,-22)]):
    p=Plate(f'sphere-turns-{i+1}','Turned sphere with visible and hidden great circles',400,350)
    v=View(p,200,160,105,yaw,pitch);v.sphere()
    p.text(30,310,['Front: equator is edge-on','Turn and look down','Keep the turn; look up'][i]);p.save()

# Vocabulary uses separate panels to keep labels readable on phones.
for i in range(5):
    p=Plate(f'solid-vocabulary-{i+1}','Solid vocabulary',400,340);v=View(p,200,155,90)
    if i==0:v.sphere()
    elif i==1:
        # Three principal ellipse sections, explicitly a transparent scaffold.
        for axis in range(3):
            v.path([tuple((.75,1.2,.7)[j]*(0 if j==axis else cos(t*pi/90) if j==(axis+1)%3 else sin(t*pi/90)) for j in range(3)) for t in range(181)],BLUE)
    elif i==2:v.box(size=(1.6,1.6,1.6))
    elif i==3:cylinder(v,(0,-1,0),(0,1,0),.7,.4)
    else:
        vs=[(-.9,-.6,-.6),(.9,-.6,-.6),(-.9,-.6,.6),(.9,-.6,.6),(-.9,.6,-.6),(.9,.6,-.6)]
        for ids in [(0,1,3,2),(0,4,5,1),(4,2,3,5),(0,2,4),(1,5,3)]:v.path([vs[k] for k in ids]+[vs[ids[0]]])
    p.text(35,310,['Sphere: turn with surface guides','Ellipsoid: unequal principal axes','Box: separate plane directions','Tapered cylinder: limb segment','Wedge: a sloping solid'][i]);p.save()

for i,axis in enumerate([(1,0,0),(.18,.12,.976)]):
    p=Plate(f'foreshortening-{i+1}','Equal physical length at different orientations',440,350)
    v=View(p,210,165,100,0,0);a=tuple(-axis[j]*1.2 for j in range(3));b=tuple(axis[j]*1.2 for j in range(3))
    cylinder(v,a,b,.42,.42);p.text(25,310,['Axis across the view: long image','Axis toward you: overlapping ends'][i]);p.save()

# Intersection of unit sphere and cylinder radius .45 along y:
# x^2+z^2=.45^2, y=sqrt(1-.45^2). This seam is computed, not invented.
for i in range(2):
    p=Plate(f'joining-forms-{i+1}','Sphere and cylinder: contact versus penetration')
    v=View(p,240,260,95,25,20);v.sphere(axes=False)
    h=sqrt(1-.45**2) if i else 1.3
    cylinder(v,(0,h,0),(0,2,0),.45,.45)
    if i:v.ring((0,h,0),(1,0,0),(0,0,1),.45,ACCENT)
    p.text(25,405,['Gap: the masses do not connect','Computed joint: a shared section'][i]);p.save()

def head(v,stage=0,features=0):
    c=(0,.42,0)
    v.sphere(c,1,True)
    if stage>=1:
        # Side-plane circle is an exact planar slice of the teaching sphere.
        v.ring((-.72,.42,0),(0,1,0),(0,0,1),sqrt(1-.72**2),BLUE)
        jaw=[(-.72,.0,.15),(-.62,-.58,.2),(-.24,-1,.70),(.24,-1,.70),(.62,-.58,.2),(.72,0,.15)]
        v.path(jaw,INK);v.path([(-.72,0,.15),(-.55,-.2,.80),(0,-.95,.76),(.55,-.2,.80),(.72,0,.15)],GUIDE)
        v.path([(0,.42,1),(0,-.2,.88),(0,-1,.70)],ACCENT)
    if stage>=2:cylinder(v,(0,-1.7,-.18),(0,-.55,-.18),.42,.35,BLUE)
    if features:
        # Deliberately simplified sockets and nose planes, not a skull model.
        for s in (-1,1):
            socket=[(s*.12,.50,.98),(s*.60,.50,.83),(s*.67,.14,.80),(s*.16,.12,1.0)]
            v.poly(socket,'#ebe5d6',BLUE)
        nose=[(0,.47,1.02),(-.15,-.22,1.16),(0,-.13,1.48),(.15,-.22,1.16)]
        v.poly(nose[:3],'#ead2ba');v.poly([nose[0],nose[2],nose[3]],'#f4e5ce')
        v.path([nose[1],nose[3]],INK)
    if features>=2:
        for s in (-1,1):
            center=(s*.38,.29,.97);v.sphere(center,.19,False)
            # Lid curves lie on the eyeball sphere; corners are equatorial.
            for top in (1,-1):
                pts=[]
                for i in range(61):
                    t=-pi/2+i*pi/60;x=.19*sin(t);y=top*.085*cos(t);z=sqrt(max(0,.19**2-x*x-y*y))
                    pts.append((center[0]+x,center[1]+y,center[2]+z))
                v.path(pts,ACCENT)
        v.ring((0,-.54,.87),(1,0,0),(0,0,1),.34,GUIDE)
        v.path([(.34*sin(t*pi/60),-.53,.87+.14*cos(t*pi/60)) for t in range(-30,31)],ACCENT)
        v.path([(-.33,-.53,.87),(0,-.72,.95),(.33,-.53,.87)],GUIDE)
    if features>=3:
        for s in (-1,1):
            v.path([(s*.64,.14,.8),(s*.70,-.14,.68),(s*.28,-.43,.96)],BLUE)
        # Near ear placeholder belongs to the side plane; far ear omitted.
        v.ring((-.75,-.02,-.04),(0,.22,0),(0,0,.13),1,INK)

for i in range(3):
    height=(350,405,480)[i]
    p=Plate(f'head-masses-{i+1}','Head scaffold: ball, side plane, jaw and neck',480,height)
    head(View(p,230,185 if i<2 else 205,105,30,8),i)
    p.text(25,height-20,['1. Orient the cranial ball','2. Flatten the side; attach the jaw','3. Seat the head on a neck mass'][i]);p.save()
for i in range(3):
    p=Plate(f'face-construction-{i+1}','Face scaffold: sockets, globes, wedge and muzzle',480,480)
    head(View(p,210,195,115,30,8),2,i+1)
    p.text(20,460,['1. Recesses and projecting nose','2. Globes, lids and mouth mass','3. Cheek planes and ear placement'][i]);p.save()
for i,(yaw,pitch) in enumerate([(0,0),(35,22),(35,-25)]):
    p=Plate(f'head-turn-{i+1}','Same constructed head in a new orientation',480,480)
    head(View(p,220,195,105,yaw,pitch),2,3)
    p.text(20,460,['Front: compare paired landmarks','Down tilt: more top surfaces','Up tilt: more undersides'][i]);p.save()

# Larger eye studies make the surface relationship readable before tiny features.
for stage in (1,2):
    p=Plate(f'eye-wrap-{stage}','Lids follow a spherical support',440,360)
    v=View(p,210,160,112,25,8);v.sphere(axes=stage==1)
    for side in (1,-1):
        for thickness in ((0,) if stage==1 else (0,.045)):
            pts=[]
            for i in range(121):
                t=-pi/2+i*pi/120;x=.94*sin(t);y=side*(.35+thickness)*cos(t)
                z=sqrt(max(0,1-x*x-y*y));pts.append((x,y,z))
            v.path(pts,ACCENT,width=3 if thickness==0 else 1)
    p.text(20,330,'Locate corners; wrap two lid paths' if stage==1 else 'Indicate thickness along the wrap');p.save()

# Mannequin: coherent joint coordinates are reused for gesture and masses.
joints={'neck':(0,2.3,0),'hip':(.15,.15,0),'ls':(-.85,1.95,0),'rs':(.85,1.8,0),'le':(-1.1,.8,.1),'re':(1.15,.8,.3),'lw':(-1.0,-.05,.4),'rw':(1.25,.15,1),'lh':(-.35,.0,0),'rh':(.65,-.1,0),'lk':(-.55,-1.4,.25),'rk':(.8,-1.4,-.2),'la':(-.65,-2.7,.2),'ra':(.8,-2.7,-.25)}
bones=[('ls','le'),('le','lw'),('rs','re'),('re','rw'),('lh','lk'),('lk','la'),('rh','rk'),('rk','ra')]
for stage in (1,2):
    p=Plate(f'figure-mannequin-{stage}','Gesture and connected mannequin masses',480,650);v=View(p,230,325,75,20,5)
    for a,b in bones:v.path([joints[a],joints[b]],ACCENT if stage==1 else GUIDE)
    v.path([(0,2.3,0),(-.1,1.3,0),(.15,.15,0)],ACCENT)
    v.path([joints['ls'],joints['rs']],BLUE);v.path([joints['lh'],joints['rh']],BLUE)
    v.sphere((0,2.9,0),.45,True)
    if stage==1:
        for q in joints.values():x,y=v.xy(q);p.oval(x,y,4,4,BLUE)
    else:
        for axis in range(3):
            v.path([tuple((-.05,1.35,0)[j]+(.78,1.0,.48)[j]*(0 if j==axis else cos(t*pi/90) if j==(axis+1)%3 else sin(t*pi/90)) for j in range(3)) for t in range(181)],BLUE)
        v.box((.15,.0,0),(1.15,.7,.7))
        for i,(a,b) in enumerate(bones):cylinder(v,joints[a],joints[b],.21 if i<4 else .30,.15 if i<4 else .20)
        for k in ('le','re','lk','rk'):v.sphere(joints[k],.18,False)
    p.text(20,620,'Gesture and landmarks' if stage==1 else 'Egg, box, tapered segments and joints');p.save()
p=Plate('figure-mannequin-3','Wedge foot and palm box with finger segments',480,580)
v=View(p,215,155,90,25,20)
vs=[(-.55,-.3,-.75),(.55,-.3,-.75),(-.6,-.3,1),(.6,-.3,1),(-.45,.4,-.65),(.45,.4,-.65),(-.6,-.02,1),(.6,-.02,1)]
for ids in [(0,1,3,2),(0,4,5,1),(4,6,7,5),(2,3,7,6),(0,2,6,4),(1,5,7,3)]:v.path([vs[i] for i in ids]+[vs[ids[0]]])
p.text(25,265,'Foot: heel height to low toe wedge')
v=View(p,210,455,85,25,20);v.box((0,0,0),(1.2,1.1,.28))
for x,length in [(-.45,.9),(-.15,1.1),(.15,1.0),(.45,.75)]:
    a=(x,.55,0);b=(x,.55+length*.55,0);c=(x,.55+length,-.22)
    cylinder(v,a,b,.10,.09);cylinder(v,b,c,.09,.065)
cylinder(v,(-.6,-.2,0),(-1.0,.25,.05),.13,.09)
p.text(25,555,'Hand: palm box; grouped finger tubes');p.save()
print('Generated constructed drawing SVGs and matching PNG previews.')
