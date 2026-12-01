import zipfile, io, numpy as np
from PIL import Image
rng=np.random.default_rng(0)
def img(lbl):
    a=np.zeros((80,80,3),np.uint8); yy,xx=np.mgrid[:80,:80]; m=(yy-40)**2+(xx-40)**2<(25+5*lbl)**2
    col=np.array([150+40*lbl,90,170])+rng.integers(-20,20,3); a[m]=np.clip(col+rng.integers(-15,15,(m.sum(),3)),0,255); 
    b=io.BytesIO(); Image.fromarray(a).save(b,"BMP"); return b.getvalue()
z=zipfile.ZipFile("fake.zip","w"); sid=1
for f in range(3):
    for lbl,cls,n in ((1,"all",4),(0,"hem",3)):
        for s in range(n):
            for c in range(8):
                name=f"UID_{sid}_{c}_1_all.bmp" if lbl else f"UID_H{sid}_{c}_1_hem.bmp"
                z.writestr(f"C-NMC_Leukemia/training_data/fold_{f}/{cls}/{name}",img(lbl))
            sid+=1
rows=["Patient_ID,new_names,labels"]; k=1
for s in range(6):
    lbl=int(s<3)
    for c in range(8):
        pid=f"UID_{100+s}_{c}_1_all.bmp" if lbl else f"UID_H{100+s}_{c}_1_hem.bmp"
        z.writestr(f"C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data/{k}.bmp",img(lbl)); rows.append(f"{pid},{k}.bmp,{lbl}"); k+=1
z.writestr("C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data_labels.csv","\n".join(rows)+"\n")
z.writestr("C-NMC_Leukemia/testing_data/C-NMC_test_final_phase_data/1.bmp",img(1)); z.close()
