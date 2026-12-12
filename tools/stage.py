"""Place a product photo (white background) onto the Ruzlia pink studio backdrop.
usage: python3 stage.py in.jpg out.jpg"""
import sys, numpy as np, cv2
from PIL import Image, ImageFilter
S=800
MINFRAC=0.04
def backdrop():
    yy,xx=np.mgrid[0:S,0:S].astype(np.float32)*(1066/S)
    d=(0.55*xx+yy-800)/1.141
    wall=np.clip((-d-50)/(701-50),0,1)**1.25
    floor=np.clip((d-40)/(747-40),0,1)**1.05
    t=np.where(d<0,wall,floor)[...,None]
    white=np.array([255,255,255],np.float32); pink=np.array([254,141,140],np.float32)
    return (white*(1-t)+pink*t).astype(np.uint8)
def cutout(im):
    a=np.asarray(im.convert('RGB')); h,w=a.shape[:2]
    bgm=((a.min(-1)>232)&((a.max(-1).astype(int)-a.min(-1))<18)).astype(np.uint8)
    ff=np.zeros((h+2,w+2),np.uint8); m=bgm.copy()*255
    seeds=[(x,0) for x in range(0,w,7)]+[(x,h-1) for x in range(0,w,7)]+[(0,y) for y in range(0,h,7)]+[(w-1,y) for y in range(0,h,7)]
    reach=np.zeros((h,w),np.uint8)
    for (x,y) in seeds:
        if m[y,x]==255 and reach[y,x]==0:
            ff[:]=0; cv2.floodFill(m.copy(),ff,(x,y),128,flags=8|(255<<8)|cv2.FLOODFILL_MASK_ONLY)
            reach|=ff[1:-1,1:-1]
    alpha=(reach==0).astype(np.uint8)*255
    # drop faint stray marks: keep pixels that are clearly non-white, then keep big components only
    solid=((a.min(-1)<215)|((a.max(-1).astype(int)-a.min(-1))>30)).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate(solid,np.ones((9,9),np.uint8)),8)
    if n>1:
        big=st[1:,cv2.CC_STAT_AREA].max(); keep=np.zeros(n,bool); keep[1:]=st[1:,cv2.CC_STAT_AREA]>=big*MINFRAC
        alpha[~keep[lab]]=0
    alpha=cv2.erode(alpha,np.ones((2,2),np.uint8)); alpha=cv2.GaussianBlur(alpha,(3,3),0)
    rgba=np.dstack([a,alpha]); out=Image.fromarray(rgba,'RGBA'); return out.crop(out.getbbox())
def stage(src,dst,hmax=0.62,wmax=0.70):
    p=cutout(Image.open(src)); bg=Image.fromarray(backdrop()).convert('RGBA')
    bw,bh=S*wmax,S*hmax; k=min(bw/p.width,bh/p.height); p=p.resize((max(1,int(p.width*k)),max(1,int(p.height*k))),Image.LANCZOS)
    base=int(S*0.80); x=(S-p.width)//2; y=base-p.height
    # contact shadow
    sh=Image.new('L',(S,S),0); sw=int(p.width*0.9); 
    from PIL import ImageDraw
    ImageDraw.Draw(sh).ellipse(((S-sw)//2,base-10,(S+sw)//2,base+14),fill=110)
    sh=sh.filter(ImageFilter.GaussianBlur(10)); dark=Image.new('RGBA',(S,S),(150,70,75,0)); dark.putalpha(sh); bg.alpha_composite(dark)
    # reflection
    r=p.transpose(Image.FLIP_TOP_BOTTOM); rh=int(min(r.height,S-base)); r=r.crop((0,0,r.width,rh))
    ra=np.asarray(r).copy(); fade=np.linspace(0.22,0,rh)[:,None]; ra[...,3]=(ra[...,3]*fade).astype(np.uint8)
    bg.alpha_composite(Image.fromarray(ra,'RGBA'),(x,base+2))
    bg.alpha_composite(p,(x,y))
    bg.convert('RGB').save(dst,quality=88,optimize=True)
if __name__=='__main__': stage(sys.argv[1],sys.argv[2],*(float(v) for v in sys.argv[3:5]))

def white(src,dst,hmax=0.80,wmax=0.80,light_bg=False):
    """Product centered on plain white, consistent size."""
    im=Image.open(src).convert('RGB')
    if light_bg:
        a=np.asarray(im).astype(int); h,w=a.shape[:2]
        luma=(a[...,0]*0.3+a[...,1]*0.59+a[...,2]*0.11)
        bgm=((luma>150)&(a[...,0]>200)).astype(np.uint8)*255
        ff=np.zeros((h+2,w+2),np.uint8); reach=np.zeros((h,w),np.uint8)
        for (x,y) in [(x,0) for x in range(0,w,9)]+[(x,h-1) for x in range(0,w,9)]+[(0,y) for y in range(0,h,9)]+[(w-1,y) for y in range(0,h,9)]:
            if bgm[y,x] and not reach[y,x]:
                ff[:]=0; cv2.floodFill(bgm.copy(),ff,(x,y),128,flags=8|(255<<8)|cv2.FLOODFILL_MASK_ONLY); reach|=ff[1:-1,1:-1]
        alpha=(reach==0).astype(np.uint8)*255
        n,lab,st,_=cv2.connectedComponentsWithStats(alpha,8)
        if n>1:
            big=st[1:,cv2.CC_STAT_AREA].max(); keep=np.zeros(n,bool); keep[1:]=st[1:,cv2.CC_STAT_AREA]>=big*0.05; alpha[~keep[lab]]=0
        alpha=cv2.GaussianBlur(cv2.erode(alpha,np.ones((2,2),np.uint8)),(3,3),0)
        p=Image.fromarray(np.dstack([np.asarray(im),alpha]),'RGBA'); p=p.crop(p.getbbox())
    else:
        p=cutout(im)
    k=min(S*wmax/p.width,S*hmax/p.height); p=p.resize((max(1,int(p.width*k)),max(1,int(p.height*k))),Image.LANCZOS)
    bg=Image.new('RGBA',(S,S),(255,255,255,255)); bg.alpha_composite(p,((S-p.width)//2,(S-p.height)//2))
    bg.convert('RGB').save(dst,quality=88,optimize=True)
