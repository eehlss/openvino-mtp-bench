"""Generate the four synthetic test images (and .npy copies) used by the vision items. Run in quality/."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import random
random.seed(7)
def font(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf","/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        try: return ImageFont.truetype(p,sz)
        except Exception: pass
    return ImageFont.load_default()
# v1: 5 red circles, 3 blue squares
im=Image.new("RGB",(640,420),"white"); d=ImageDraw.Draw(im)
pos=[(70,70),(210,60),(350,90),(490,70),(120,200),(300,230),(470,220),(560,330)]
for i,(x,y) in enumerate(pos):
    if i<5 and i!=4: pass
slots=[(80,80),(240,70),(400,90),(540,80),(110,230),(270,250),(430,230),(560,330)]
for i,(x,y) in enumerate(slots[:5]): d.ellipse([x-35,y-35,x+35,y+35],fill=(220,30,30))
for (x,y) in slots[5:]: d.rectangle([x-35,y-35,x+35,y+35],fill=(30,60,220))
im.save("v1.png")
# v2: invoice text
im=Image.new("RGB",(640,320),"white"); d=ImageDraw.Draw(im)
d.text((30,30),"INVOICE 4821",fill="black",font=font(40))
d.text((30,110),"Widgets x3 ........ 13.50",fill="black",font=font(26))
d.text((30,150),"Gadgets x2 ........ 20.00",fill="black",font=font(26))
d.text((30,190),"Shipping ........... 5.00",fill="black",font=font(26))
d.line([30,235,600,235],fill="black",width=3)
d.text((30,250),"TOTAL  38.50",fill="black",font=font(36))
im.save("v2.png")
# v3: bar chart
im=Image.new("RGB",(640,420),"white"); d=ImageDraw.Draw(im)
vals={"A":12,"B":30,"C":21,"D":7}; x=80; base=360
d.line([50,base,600,base],fill="black",width=3)
for k,v in vals.items():
    h=v*10; d.rectangle([x,base-h,x+90,base],fill=(60,120,200)); d.text((x+30,base+8),k,fill="black",font=font(28)); d.text((x+25,base-h-34),str(v),fill="black",font=font(26)); x+=130
im.save("v3.png")
# v4: three boxes
im=Image.new("RGB",(640,260),"white"); d=ImageDraw.Draw(im)
for i,c in enumerate([(30,160,60),(250,210,20),(130,50,170)]): d.rectangle([40+i*200,50,200+i*200,210],fill=c)
im.save("v4.png")
# raw RGB arrays for the GenAI (non-server) runner: shape (H, W, 3) uint8
for n in ("v1","v2","v3","v4"):
    np.save(n + ".npy", np.array(Image.open(n + ".png").convert("RGB")))
