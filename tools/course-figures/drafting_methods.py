"""Computed, dependency-free SVG teaching figures for Geometry I.

Run: uv run python tools/course-figures/drafting_methods.py
All artwork is original schematic teaching material, not historical facsimiles.
"""
from pathlib import Path
from math import sqrt, cos, sin, pi
from html import escape

OUT = Path(__file__).resolve().parents[2] / 'static/courses/geometry-drafting-table'
OUT.mkdir(parents=True, exist_ok=True)
INK, GUIDE, ACCENT = '#233647', '#87949e', '#a43f20'

class Figure:
    def __init__(self, title, panels):
        self.panels = panels
        self.height = 320 * panels + 65
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 {self.height}" role="img"><title>{escape(title)}</title><rect width="640" height="{self.height}" fill="#fffdf7"/>', f'<text x="24" y="32" font-size="22" font-family="sans-serif" fill="{INK}">{escape(title)}</text>']
    def panel(self, n, title, caption):
        self.offset = 65 + n*320
        self.parts.append(f'<path d="M24 {self.offset}H616" stroke="#d8d9d4"/>')
        self.text(16, 22, title, 18)
        self.text(16, 300, caption, 15)
    def text(self,x,y,s,size=16):
        self.parts.append(f'<text x="{x+24}" y="{y+self.offset}" font-size="{size}" font-family="sans-serif" fill="{INK}">{escape(s)}</text>')
    def line(self,a,b,accent=False,dash=False):
        self.parts.append(f'<path d="M{a[0]+24},{a[1]+self.offset}L{b[0]+24},{b[1]+self.offset}" fill="none" stroke="{ACCENT if accent else GUIDE}" stroke-width="{3 if accent else 1.5}"'+(' stroke-dasharray="6 5"' if dash else '')+'/>')
    def circle(self,p,r):
        self.parts.append(f'<circle cx="{p[0]+24}" cy="{p[1]+self.offset}" r="{r}" fill="none" stroke="{GUIDE}" stroke-width="1.2"/>')
    def point(self,p,name,dx=7,dy=-8):
        self.parts.append(f'<circle cx="{p[0]+24}" cy="{p[1]+self.offset}" r="3" fill="{INK}"/>')
        self.text(p[0]+dx,p[1]+dy,name)
    def poly(self,points,accent=True):
        for a,b in zip(points,points[1:]): self.line(a,b,accent)
    def save(self,name):
        svg = ''.join(self.parts)+'</svg>'
        # Only the per-step crops are written: the lessons reference those,
        # and separate steps stay legible inside the app's image-height limit.
        bounds = {
            'method-bisector.svg': (130, 40, 370, 240),
            'method-transfer.svg': (190, 35, 270, 220),
            'method-thirds.svg': (90, 45, 440, 240),
            'method-grid.svg': (185, 40, 245, 235),
            'method-pentagon.svg': (155, 45, 270, 240),
            'method-angle-copy.svg': (100, 55, 350, 235),
        }
        x, y, width, height = bounds[name]
        for n in range(self.panels):
            cropped = svg.replace(f'viewBox="0 0 640 {self.height}"',
                                  f'viewBox="{x} {65+n*320+y} {width} {height}"')
            (OUT/name.replace('.svg',f'-{n+1}.svg')).write_text(cropped,encoding='utf-8')

f=Figure('Equal circles: triangle, then midpoint',3)
A,B=(240,160),(340,160); P=(290,160-50*sqrt(3)); Q=(290,160+50*sqrt(3))
for n,title,cap in [(0,'1. Draw circles A through B, and B through A','Each crossing is one radius from both centres.'),(1,'2. Join A, B and the upper crossing P','AP = BP = AB: an equilateral triangle.'),(2,'3. Join BOTH crossings; meet AB at M','PQ is the perpendicular bisector; AM = MB.')]:
    f.panel(n,title,cap);f.circle(A,100);f.circle(B,100);f.line(A,B,True)
    if n==1:f.poly([A,P,B])
    if n==2:f.line(P,Q,True);f.point(Q,'Q');f.point((290,160),'M',8,22)
    for p,s in [(A,'A'),(B,'B'),(P,'P')]:f.point(p,s)
f.save('method-bisector.svg')

f=Figure('Transfer a length: Euclid I.2',3)
# Exact equilateral construction; G and L extend equal sides by BC.
D=(280,65); A=(230,65+50*sqrt(3)); B=(330,65+50*sqrt(3)); C=(370,65+50*sqrt(3))
G=(350,65+70*sqrt(3));L=(210,65+70*sqrt(3))
for n,title,cap in [(0,'1. Build equilateral DAB','DA = DB. The length to move is BC.'),(1,'2. Extend DB; mark G with BG = BC','Circle: centre B, through C. Take G beyond B.'),(2,'3. Swing DG across to the ray DA','DL = DG; subtract DA = DB to leave AL = BG = BC.')]:
    f.panel(n,title,cap);f.poly([A,D,B,A],False);f.line(B,C,True)
    if n>=1:f.line(D,G);f.circle(B,40);f.line(B,G,True);f.point(G,'G')
    if n==2:
        f.line(D,L);f.line(A,L,True);f.point(L,'L',-18,20)
        # Arc on circle centred D joining the two extended rays.
        f.parts.append(f'<path d="M{L[0]+24},{L[1]+f.offset} A140,140 0 0 0 {G[0]+24},{G[1]+f.offset}" fill="none" stroke="{GUIDE}"/>')
    for p,s in [(D,'D'),(A,'A'),(B,'B'),(C,'C')]:f.point(p,s)
f.save('method-transfer.svg')

f=Figure('Divide a baseline into thirds',3)
A,B,D,E,F=(90,250),(480,250),(155,190),(220,130),(285,70)
K,J=(220,250),(350,250)
for n,title,cap in [(0,'1. Step three equal strides along a sloping ray','AD = DE = EF. The ray must leave the baseline.'),(1,'2. Join the final step F to B','FB determines the direction of all dividing lines.'),(2,'3. Through D and E, construct parallels to FB','The intersections K and J divide AB into equal thirds.')]:
    f.panel(n,title,cap);f.line(A,B,True);f.line(A,F)
    for p,s in [(A,'A'),(B,'B'),(D,'D'),(E,'E'),(F,'F')]:f.point(p,s)
    if n>=1:f.line(F,B)
    if n==2:
        f.line(D,K,True);f.line(E,J,True);f.point(K,'K',0,22);f.point(J,'J',0,22)
f.save('method-thirds.svg')

f=Figure('Grid transfer: preserve both directions',2)
outline=[(1,0),(3,0),(3,1),(2.5,1.5),(3,3),(2,4),(1,3),(1.5,1.5),(1,1),(1,0)]
for n,scale in [(0,38),(1,50)]:
    f.panel(n, '1. Small study: four by four cells' if n==0 else '2. Enlargement: same four by four cells', 'Plot corners and grid crossings before joining the contour.')
    ox,oy=180,55
    for i in range(5):
        f.line((ox+i*scale,oy),(ox+i*scale,oy+4*scale))
        f.line((ox,oy+i*scale),(ox+4*scale,oy+i*scale))
    f.poly([(ox+x*scale,oy+y*scale) for x,y in outline])
    for x,y in outline[:-1]:f.point((ox+x*scale,oy+y*scale),'',0,0)
f.save('method-grid.svg')

f=Figure('Pentagon: construct the side, then walk it',3)
O=(290,160);r=85;B=(290,75);A2=(205,160);A=(375,160);M=(247.5,160);C=(290+r*(sqrt(5)-1)/2,160)
for n,title,cap in [(0,'1. Bisect the left radius OA2 at M','B is on the perpendicular radius. OM = half the radius.'),(1,'2. Circle M through B cuts the diameter at C','Choose C inside the circle, on the other side of O.'),(2,'3. Use BC as the compass opening on the rim','Starting at B, five equal chords close the pentagon.')]:
    f.panel(n,title,cap);f.circle(O,r);f.line(A2,A);f.line(O,B)
    for p,s in [(O,'O'),(B,'B'),(A2,'A2'),(A,'A')]:f.point(p,s,7,20 if s=='O' else -8)
    if n<2:f.point(M,'M',-8,22)
    if n==1:f.circle(M,r*sqrt(5)/2);f.line(B,C,True);f.point(C,'C',6,22)
    if n==2:
        points=[(O[0]+r*cos(-pi/2+i*2*pi/5),O[1]+r*sin(-pi/2+i*2*pi/5)) for i in range(5)]
        f.poly(points+[points[0]])
f.save('method-pentagon.svg')

f=Figure('Copy an angle by copying its chord',2)
for n in range(2):
    f.panel(n,'1. Capture the source triangle' if n==0 else '2. Rebuild all three sides at W','Equal radii plus equal chord force equal angles (SSS).')
    V=(200,175);P=(300,175);Q=(250,175-50*sqrt(3))
    f.circle(V,100);f.poly([P,V,Q],False);f.line(P,Q,True)
    for p,s in [(V,'V' if n==0 else 'W'),(P,'B' if n==0 else "P'"),(Q,'P' if n==0 else 'R')]:f.point(p,s)
    if n==1:f.circle(P,100)
f.save('method-angle-copy.svg')
print('Generated six staged drafting-method SVGs.')
