"""Rebuild picture-plane lesson figures: uv run --with pillow python tools/generate-picture-plane-figures.py.

All perspective coordinates use a pinhole projection; SVGs are self-contained.
PNGs are equivalent local previews, generated with the same drawing commands.
"""
from pathlib import Path
from math import cos, sin, pi
from html import escape
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / 'static/courses/geometry-picture-plane'
OUT.mkdir(parents=True, exist_ok=True)
INK, BLUE, RED, GREY, BG = '#263442', '#176b84', '#b44c35', '#869099', '#fffdf7'

class Canvas:
    def __init__(self, name, title, h=450):
        self.name, self.h = name, h
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" role="img"><title>{escape(title)}</title><rect width="1080" height="{h}" fill="{BG}"/>']
        self.im = Image.new('RGB', (1080, h), BG)
        self.d = ImageDraw.Draw(self.im)
        self.text((24, 31), title, 23)
    def line(self, a, b, color=INK, width=2):
        self.svg.append(f'<line x1="{a[0]:.3f}" y1="{a[1]:.3f}" x2="{b[0]:.3f}" y2="{b[1]:.3f}" stroke="{color}" stroke-width="{width}"/>')
        self.d.line([a,b], fill=color, width=width)
    def poly(self, points, color=INK, width=2):
        for a,b in zip(points, points[1:]): self.line(a,b,color,width)
    def text(self, p, text, size=17, color=INK):
        self.svg.append(f'<text x="{p[0]}" y="{p[1]}" font-family="Arial,sans-serif" font-size="{size}" fill="{color}">{escape(text)}</text>')
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            font = ImageFont.load_default(size=size)
        self.d.text((p[0],p[1]-size), text, fill=color, font=font)
    def dot(self,p,label='',off=(6,-8),color=BLUE):
        self.svg.append(f'<circle cx="{p[0]}" cy="{p[1]}" r="4" fill="{color}"/>')
        self.d.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),fill=color)
        if label: self.text((p[0]+off[0],p[1]+off[1]),label,16,color)
    def save(self):
        (OUT/(self.name+'.svg')).write_text('\n'.join(self.svg)+ '</svg>', encoding='utf-8')
        self.im.save(OUT/(self.name+'.png'))
        if self.name in ('workshop-floor','workshop-ellipse','workshop-repeat','workshop-point-projection'):
            for n in range(3):
                source='\n'.join(self.svg).replace(f'viewBox="0 0 1080 {self.h}"', f'viewBox="{n*355} 50 355 {self.h-50}"')+'</svg>'
                (OUT/(self.name+f'-{n+1}.svg')).write_text(source,encoding='utf-8')

# Stage a floor using d=4, eye height=2, unit tiles and a near edge at z=0.
c = Canvas('workshop-floor', 'A square floor: equal widths, a distance point, then row lines', 440)
for stage in range(3):
    ox=30+stage*355
    P=lambda x,z:(ox+85+4*x/(4+z)*35, 150+8/(4+z)*70)
    C=(ox+85,150); D=(ox+225,150)
    c.text((ox,75), ['1  Set the frame','2  Cross the diagonal','3  Carry rows across'][stage],19)
    c.line((ox,150),(ox+320,150),GREY)
    c.dot(C,'C'); c.dot(D,'D')
    for x in range(5):
        c.line(P(x,0),C,GREY)
        c.dot(P(x,0),str(x),(0,22))
    c.line(P(0,0),P(4,0),INK,3)
    if stage>0:
        c.line(P(0,0),D,RED,3)
        for n in range(1,5): c.dot(P(n,n),str(n),(7,12),RED)
    if stage>1:
        for n in range(1,5): c.line(P(0,n),P(4,n),BLUE,3)
    c.text((ox,365), ['Equal units on the near edge.','Crossings give depths 1, 2, 3, 4.','Horizontal lines complete the grid.'][stage],16)
    c.text((ox,393), ['CD = 4 units; eye height = 2.','One diagonal, no guessed gaps.','Rows narrow at a changing rate.'][stage],16)
c.save()

# Piero-inspired point transfer: E=(0,2,-4), A=(2,1,2), plane z=0.
c=Canvas('workshop-point-projection','Plan + elevation: locate one point before building the object',470)
c.text((30,75),'1  PLAN: find sideways position',19)
plan=lambda x,z:(150+x*40,250-z*40)
E=plan(0,-4); A=plan(2,2); Q=plan(4/3,0)
c.line((30,250),(320,250),GREY); c.text((35,237),'picture plane (z = 0)',15)
c.line(E,A,BLUE); c.dot(E,'E: eye',(6,20)); c.dot(A,'A plan'); c.dot(Q,'Q',(8,20))
c.line(plan(0,2),A,GREY); c.text((135,153),'x = 2',15)
c.text((30,439),'Q is 4/3 units right of centre.',16)
c.text((375,75),'2  ELEVATION: find height',19)
side=lambda z,y:(535+z*40,340-y*40)
E=side(-4,2); A=side(2,1); R=side(0,4/3)
c.line(side(0,0),side(0,3.8),GREY); c.line(side(-4,0),side(4,0),GREY)
c.text((548,124),'picture plane',15); c.line(E,A,BLUE)
c.dot(E,'E',(0,-12)); c.dot(A,'A side',(8,4)); c.dot(R,'R',(8,-10))
c.text((383,366),'ground: y = 0',15); c.text((375,439),'R is 4/3 units above ground.',16)
c.text((745,75),'3  PICTURE: combine both',19)
pic=lambda x,y:(795+x*40,350-y*40)
c.line(pic(-.5,0),pic(4,0),GREY); c.line(pic(0,0),pic(0,4),GREY)
c.line(pic(-.5,2),pic(4,2),GREY); c.text((830,260),'horizon: y = 2',15)
c.line(pic(4/3,0),pic(4/3,4/3),BLUE)
c.line(pic(0,4/3),pic(4/3,4/3),BLUE); c.dot(pic(4/3,4/3),"A'",(8,-9))
c.text((745,397),"A' = (4/3, 4/3)",17)
c.text((745,439),'Same unit scale in all three views.',16)
c.save()

c=Canvas('workshop-ellipse','A circle inside a square: project the landmarks, then fit the curve',450)
for stage in range(3):
    ox=30+stage*355
    # horizontal circle centred x=0,z=4; eye at (0,3,0), plane z=2
    P=lambda x,z:(ox+150+2*x/z*125,120+6/z*125)
    square=[(-1,3),(1,3),(1,5),(-1,5),(-1,3)]
    c.text((ox,75),['1  Square and diagonals','2  Four contacts + four guides','3  Smooth curve; shifted centre'][stage],18)
    c.poly([P(x,z) for x,z in square],GREY)
    c.line(P(-1,3),P(1,5),GREY);c.line(P(1,3),P(-1,5),GREY)
    O=P(0,4); c.dot(O,'O',(7,-9))
    if stage>0:
        for t in [i*pi/4 for i in range(8)]: c.dot(P(cos(t),4+sin(t)),color=BLUE)
        c.line(P(-1,4),P(1,4),BLUE); c.line(P(0,3),P(0,5),BLUE)
    if stage==2:
        c.poly([P(cos(i*pi/90),4+sin(i*pi/90)) for i in range(181)],INK,3)
        # ellipse centre y = projected mean of near/far depth extrema, not P(0,4)
        ec=(P(0,3)[0],(P(0,3)[1]+P(0,5)[1])/2)
        c.dot(ec,'ellipse centre',(9,18),RED)
    c.text((ox,405),['O is the image of the circle centre.','Contacts are projected side midpoints.','O is for the hub; not the curve centre.'][stage],16)
c.save()

c=Canvas('workshop-repeat','Find the centre; repeat ONE bay; then advance the starting corner',445)
for stage in range(3):
    ox=25+stage*355
    P=lambda t,h:(ox+20+270*t/(t+2),325-140*(h+0.4*t)/(1+t/2))
    # Equivalent perspective maps y numerator affine / denominator; tops/bottoms share VP.
    c.text((ox,75),['1  Cross the diagonals','2  First bay to second','3  Second bay to third'][stage],19)
    for h in (0,1): c.line(P(0,h),P(5,h),GREY)
    for t in range(2+stage):
        c.line(P(t,0),P(t,1),INK)
    if stage==0:
        c.line(P(0,0),P(1,1),BLUE);c.line(P(0,1),P(1,0),BLUE)
        c.dot(P(.5,.5),'centre',(8,12))
    else:
        start=stage-1
        c.line(P(start,0),P(start+2,1),RED,3)
        c.dot(P(start+1,.5),'M',(8,2))
        c.dot(P(start,0),'start',(0,23))
        c.dot(P(start+2,1),'new top',(0,-12))
    c.text((ox,405),['Divide through this centre vertically.','Bisect far post; extend start-to-M.','Move start forward by one bay.'][stage],16)
c.save()

c=Canvas('workshop-shadow','A point lamp: two rays locate a shadow tip',440)
# world P=(x,y,z), eye at (0,3,0), plane z=2
P=lambda x,y,z:(190+2*x/z*330,140+2*(3-y)/z*210)
L=(-1,3.5,5); F=(-1,0,5); B=(1,0,6); T=(1,1.5,6)
# Intersection L + t(T-L) at ground: t=3.5/(3.5-1.5)=1.75
S=(2.5,0,6.75)
for stage in range(2):
    dx=stage*525
    p=lambda q:(P(*q)[0]+dx,P(*q)[1])
    c.text((25+dx,75),['1  Set lamp, foot, post','2  Extend both lines to S'][stage],20)
    c.line(p(L),p(F),GREY);c.line(p(B),p(T),INK,4)
    for q,label in ((L,'L'),(F,'F'),(B,'B'),(T,'T')): c.dot(p(q),label)
    if stage:
        c.line(p(L),p(S),RED);c.line(p(F),p(S),BLUE)
        c.line(p(B),p(S),INK,5);c.dot(p(S),'S',(6,16))
    c.text((25+dx,387),['F is vertically beneath L on the ground.','S = line(F,B) intersect line(L,T).'][stage],18)
    c.text((25+dx,415),['The lamp is higher than the post.','Darken B-S, not the construction rays.'][stage],17)
c.save()
