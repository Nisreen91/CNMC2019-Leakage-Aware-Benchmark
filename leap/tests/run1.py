import os, sys, time
os.environ.update(LEAP_WS=os.path.abspath("ws"), LEAP_LOCAL=os.path.abspath("local"), LEAP_SMOKE="1")
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","src"))
from leap import config as C
C.DEEP_MODELS={k:v for k,v in C.DEEP_MODELS.items() if k in ("EfficientNet-B0","ViT-Tiny")}
C.SCHEDULE={"cnn":dict(max_epochs=2,patience=1,warmup_epochs=0,cosine=False),"vit":dict(max_epochs=2,patience=1,warmup_epochs=1,cosine=True)}
C.VIT_REF.update(max_epochs=2)
C.N_BOOT=50
C.SEEDS=[42,123]
from leap import pipeline, train as T, classical as K, evaluate as E
t=time.time()
P=pipeline.prepare(variants=("raw","macenko"),check_hash=False,zip_path="fake.zip")
print(P["summary"]); print(P["split_report"])
for b in ("E0a","E0b","E1","E2","E3","VITREF"):
    T.run_block(b,P["caches"],P["labels"],P["splits"],models=(["EfficientNet-B0"] if b=="E3" else None),pretrained=False,num_workers=0,max_batches=2)
T.run_block("E0a",P["caches"],P["labels"],P["splits"],pretrained=False,num_workers=0,max_batches=2)  # resume check
X=K.extract_features(P["caches"]["raw"],pretrained=False)
K.run_classical(X,P["labels"],P["splits"])
rows,store=E.evaluate_all(P["labels"],P["subjects"])
print(len(rows),"groups"); print({k:round(v,3) for k,v in rows[0].items() if isinstance(v,float)})
print(E.leakage(rows)[:2])
tests=E.prespecified_tests(store,P["labels"],P["subjects"])
for r in tests[:4]: print(r)
print(E.holdout_effect_ci(store,P["labels"],P["subjects"],"EfficientNet-B0","macenko"))
print("total",time.time()-t)
