import cv2, numpy as np, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
rng=np.random.default_rng(3)
ppm=2.0; W,H=800,1000  # mm, inner opening
img=np.full((int(H*ppm),int(W*ppm),3),(205,215,225),np.uint8)  # back wall
img=(img+rng.normal(0,4,img.shape)).clip(0,255).astype(np.uint8)
boards=[320,650,1000]  # bottom of each shelf (mm from top)
for b in boards[:-1]:
    cv2.rectangle(img,(0,int(b*ppm)),(img.shape[1],int((b+20)*ppm)),(60,100,150),-1)
items=[];x=20
def add(shelf,x,w,h,col,shape="rect"):
    bot=boards[shelf]; y1=bot-h
    p=lambda v:int(round(v*ppm))
    if shape=="rect":
        cv2.rectangle(img,(p(x),p(y1)),(p(x+w)-1,p(bot)-1),col,-1)
        cv2.line(img,(p(x+3),p(y1+h*0.2)),(p(x+w-3),p(y1+h*0.2)),(240,240,240),2)
    else:
        cv2.ellipse(img,(p(x+w/2),p(y1+h*0.6)),(p(w/2)-1,p(h*0.4)-1),0,0,360,col,-1)
        cv2.rectangle(img,(p(x+w*0.3),p(y1)),(p(x+w*0.7)-1,p(y1+h*0.3)),col,-1)
    items.append(dict(label="book" if shape=="rect" and h>w else ("stack of books" if shape=="rect" else "vase"),
                      shelf=shelf,box_mm=[x,y1,x+w,bot],w=w,h=h,col=col))
# shelf 0: row of touching books + vase
cols=[(40,40,180),(180,60,40),(40,150,60),(30,30,30),(60,180,220)]
x=30
for c,(w,h) in zip(cols,[(28,230),(35,250),(22,210),(40,240),(30,200)]):
    add(0,x,w,h,c); x+=w+2
add(0,400,120,180,(150,80,160),"vase")
# shelf 1: flat stack + books
add(1,50,220,60,(90,90,200)); add(1,320,30,260,(30,120,200)); add(1,354,26,240,(200,200,60)); add(1,600,140,200,(70,160,120),"vase")
# shelf 2
x=100
for c,(w,h) in zip([(120,40,40),(40,40,120),(200,120,40)],[(45,300),(38,280),(32,260)]):
    add(2,x,w,h,c); x+=w+3
# embed in a larger 'room' and warp with perspective
room=np.full((2600,2200,3),(170,175,180),np.uint8); room=(room+rng.normal(0,6,room.shape)).clip(0,255).astype(np.uint8)
src=np.float32([[0,0],[img.shape[1]-1,0],[img.shape[1]-1,img.shape[0]-1],[0,img.shape[0]-1]])
dst=np.float32([[260,180],[1880,300],[1830,2420],[300,2330]])
M=cv2.getPerspectiveTransform(src,dst)
warped=cv2.warpPerspective(img,M,(2200,2600),flags=cv2.INTER_CUBIC)
mask=cv2.warpPerspective(np.full(img.shape[:2],255,np.uint8),M,(2200,2600))
room[mask>0]=warped[mask>0]
room=cv2.GaussianBlur(room,(3,3),0)
cv2.imwrite(os.path.join(HERE, "synthetic_shelf_full.jpg"),room,[cv2.IMWRITE_JPEG_QUALITY,92])
# boxes as a user would draw them on the rectified image: loose by a few mm
boxes=[]
for it in items:
    x1,y1,x2,y2=it["box_mm"]; j=lambda:rng.uniform(2,6)
    boxes.append({"label":it["label"],"box":[(x1-j())*ppm,(y1-j())*ppm,(x2+j())*ppm,(y2+j()*0.3)*ppm]})
json.dump(boxes,open(os.path.join(HERE, "boxes.json"),"w"))
json.dump(items,open(os.path.join(HERE, "truth.json"),"w"))
print(";".join(f"{x:.0f},{y:.0f}" for x,y in dst))
