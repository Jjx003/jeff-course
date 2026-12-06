"""Deterministic teaching plates for Geometry III. Run: uv run tools/generate-geometry-form-figures.py."""
from pathlib import Path
from math import sin, cos, pi, exp
from html import escape

OUT = Path(__file__).resolve().parents[1] / 'static/courses/geometry-form-and-pattern'
OUT.mkdir(parents=True, exist_ok=True)
INK, GUIDE, ACCENT = '#263846', '#788b98', '#b55325'

def line(a, b, color=INK, dash=False):
    return f'<path d="M{a[0]:.2f},{a[1]:.2f} L{b[0]:.2f},{b[1]:.2f}" fill="none" stroke="{color}" stroke-width="2"'+(' stroke-dasharray="5 5"' if dash else '')+'/>'
def path(points, color=INK):
    return '<path d="M'+' L'.join(f'{x:.2f},{y:.2f}' for x,y in points)+f'" fill="none" stroke="{color}" stroke-width="2.5"/>'
def label(x,y,s,size=16):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{INK}">{escape(s)}</text>'
def ellipse(x,y,rx,ry,color=INK,dash=False):
    return f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="none" stroke="{color}" stroke-width="2"'+(' stroke-dasharray="5 5"' if dash else '')+'/>'
def plate(name,title,body,footer):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 420" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(footer)}</desc><rect width="960" height="420" fill="#faf8f1"/><g font-family="Arial, sans-serif">'+label(24,32,title,22)+''.join(body)+label(24,398,footer,15)+'</g></svg>'
    # The box and cylinder plates are used only as per-step crops.
    if name not in ('studio-box.svg', 'studio-round.svg'):
        (OUT/name).write_text(svg,encoding='utf-8')
    if name != 'studio-spirals.svg':
        for i in range(3):
            panel=svg.replace('viewBox="0 0 960 420"',f'viewBox="{i*320-45} 80 410 290"')
            (OUT/name.replace('.svg',f'-{i+1}.svg')).write_text(panel,encoding='utf-8')

# A true central projection of a cube; diagonal intersections are projected face centres.
def project(p,ox):
    x,y,z=p
    u=.8660254*x+.5*z
    d=-.5*x+.8660254*z
    v=.94*y-.342*d
    depth=.342*y+.94*d
    return ox+85*u/(1+depth/7),205-85*v/(1+depth/7)
corners=[(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
edges=[(a,b) for i,a in enumerate(corners) for b in corners[i+1:] if sum(x!=y for x,y in zip(a,b))==1]
faces=[(a,s) for a in range(3) for s in (-1,1)]
body=[]
for n,ox in enumerate((165,480,795)):
    body += [label(ox-125,65,('1. Draw through the box','2. Cross face diagonals','3. Join adjacent centres')[n])]
    body += [line(project(a,ox),project(b,ox),GUIDE,n>0) for a,b in edges]
    if n==1:
        for axis,s in faces:
            f=[p for p in corners if p[axis]==s]
            body += [line(project(f[0],ox),project(f[3],ox),ACCENT),line(project(f[1],ox),project(f[2],ox),ACCENT)]
    if n==2:
        c=[tuple(s if i==axis else 0 for i in range(3)) for axis,s in faces]
        body += [line(project(a,ox),project(b,ox),ACCENT) for i,a in enumerate(c) for b in c[i+1:] if sum(x*y for x,y in zip(a,b))==0]
plate('studio-box.svg','From a box to an octahedron',body,'Construction view: all edges shown. Adjacent face centres join; opposite face centres do not.')

body=[]
for n,(cx,ry) in enumerate(((160,15),(480,40),(800,70))):
    body += [label(cx-120,68,('1. Long side view','2. Oblique view','3. Look toward the end')[n])]
    height=(150,115,55)[n]
    top=150
    body += [line((cx,top-ry-15),(cx,top+height+ry+15),GUIDE,True),ellipse(cx,top,80,ry),line((cx-80,top),(cx-80,top+height)),line((cx+80,top),(cx+80,top+height))]
    for y in (top+height/2,top+height):
        body += [path([(cx+80*cos(t*pi/60),y+ry*sin(t*pi/60)) for t in range(61)],ACCENT),path([(cx+80*cos(t*pi/60),y-ry*sin(t*pi/60)) for t in range(61)],GUIDE)]
plate('studio-round.svg','Cylinder studies: axis, rims, and wrapping bands',body,'Distant-view (parallel projection) model. Rear half-bands are construction lines; lighten or erase them.')

body=[]
for n,cx in enumerate((165,480,795)):
    cy,r=218,100
    pts=[(cx+r*cos(i*pi/3),cy+r*sin(i*pi/3)) for i in range(6)]
    body += [label(cx-125,70,('1. Step one radius','2. Mark six stations','3. Repeat one petal')[n]),ellipse(cx,cy,r,r,GUIDE)]
    if n==0: body += [ellipse(cx+r,cy,r,r,ACCENT),line((cx,cy),pts[0],INK)]
    else:
        body += [line((cx,cy),p,GUIDE) for p in pts]
        for x,y in pts: body += [f'<circle cx="{x}" cy="{y}" r="4" fill="{ACCENT}"/>']
        if n==2:
            # Petals: two quadratic arcs, repeated by rigid rotations.
            for i in range(6):
                body += [f'<path d="M0,0 Q35,-27 86,0 Q35,27 0,0" transform="translate({cx} {cy}) rotate({i*60})" fill="none" stroke="{ACCENT}" stroke-width="2.5"/>']
plate('studio-rosette.svg','Lay out ornament before drawing its detail',body,'Radius stepping gives exact 60-degree stations. The petal is a designed curve, not a Euclidean construction.')

body=[label(40,70,'1. Establish a measured envelope'),label(365,70,'2. Place widths on one axis'),label(670,70,'3. Fair a curve through landmarks')]
for n,cx in enumerate((155,475,795)):
    body += [line((cx,100),(cx,350),GUIDE,True)]
    widths=[(115,28),(155,23),(215,73),(280,62),(340,37)]
    body += [line((cx-85,100),(cx+85,100),GUIDE),line((cx-85,350),(cx+85,350),GUIDE)]
    if n>0:
        for y,w in widths: body += [line((cx-w,y),(cx+w,y),GUIDE),ellipse(cx-w,y,3,3,ACCENT),ellipse(cx+w,y,3,3,ACCENT)]
    if n==2:
        for side in (-1,1):
            # Smooth interpolation passes through every displayed landmark.
            slopes=[]
            for i,(y,w) in enumerate(widths):
                lo=max(0,i-1); hi=min(len(widths)-1,i+1)
                slopes.append((widths[hi][1]-widths[lo][1])/(widths[hi][0]-widths[lo][0]))
            curve=f'M{cx+side*widths[0][1]},{widths[0][0]}'
            for i,((y0,w0),(y1,w1)) in enumerate(zip(widths,widths[1:])):
                dy=(y1-y0)/3
                curve+=f' C{cx+side*(w0+slopes[i]*dy)},{y0+dy} {cx+side*(w1-slopes[i+1]*dy)},{y1-dy} {cx+side*w1},{y1}'
            body.append(f'<path d="{curve}" fill="none" stroke="{INK}" stroke-width="3"/>')
        body += [ellipse(cx,115,28,7),ellipse(cx,340,37,8)]
plate('studio-proportion.svg','A vessel: compare first, then construct, then observe',body,'Landmarks constrain a block-in. Curves are observed/adjusted; measured widths do not determine one unique outline.')

body=[]
for n,cx in enumerate((245,700)):
    pts=[]
    for i in range(601):
        t=i/600*4*pi
        r=12+8*t if n==0 else 12*exp(.18*t)
        pts.append((cx+r*cos(t),220+r*sin(t)))
    body += [label(cx-170,70,('Constant radial gap: r = a + bθ','Constant scale factor: r = ae^(bθ)')[n]),path(pts,ACCENT),line((cx,220),(cx+130,220),GUIDE)]
plate('studio-spirals.svg','Two design models; compare either against the actual object',body,'Measure successive crossings on the same ray. Natural shells and horns need observation, not an assumed formula.')
