#!/usr/bin/env python
# Kaggle training entrypoint. Upload this file, deep_models.py, sequences_igcc.npz and metadata.json.
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from deep_models import build_deep_model

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def metrics(y,p):
    return {"mae":float(mean_absolute_error(y,p)),
            "rmse":float(np.sqrt(mean_squared_error(y,p))),
            "r2":float(r2_score(y,p))}

def fit_one(name, arrays, meta, out, cfg, device, seed, feature_names):
    seed_all(seed)
    Xtr, ytr = arrays["X_train"], arrays["y_train"]
    Xv, yv = arrays["X_valid"], arrays["y_valid"]
    Xt, yt = arrays["X_test"], arrays["y_test"]
    ys=StandardScaler()
    ytr_s=ys.fit_transform(ytr.reshape(-1,1)).ravel()
    yv_s=ys.transform(yv.reshape(-1,1)).ravel()
    model=build_deep_model(name,Xtr.shape[-1],cfg,Xtr.shape[1]).to(device)
    ds=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(ytr_s.astype("float32")))
    loader=DataLoader(ds,batch_size=cfg["batch_size"],shuffle=True,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    loss_fn=nn.MSELoss(); best=float("inf"); best_state=None; best_epoch=0; stale=0; hist=[]
    xv=torch.from_numpy(Xv).to(device); yv_t=torch.from_numpy(yv_s.astype("float32")).to(device)
    for epoch in range(1,cfg["epochs"]+1):
        model.train(); losses=[]
        for xb,yb in loader:
            xb=xb.to(device); yb=yb.to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(xb),yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad(): vl=float(loss_fn(model(xv),yv_t).cpu())
        hist.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"validation_loss":vl})
        if vl < best-1e-6:
            best=vl; best_epoch=epoch; stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=cfg["patience"]: break
    if best_state is None: raise RuntimeError("No s'ha guardat cap checkpoint.")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred_s=model(torch.from_numpy(Xt).to(device)).cpu().numpy()
    pred=ys.inverse_transform(pred_s.reshape(-1,1)).ravel()
    row={"model":name,"best_epoch":best_epoch,**metrics(yt,pred)}
    pred_df=pd.DataFrame({"y_true":yt,"y_pred":pred})
    # sequence_metadata.csv stores all samples in train/validation/test order by original construction;
    # filter it by split to align with the NPZ arrays.
    meta_test=meta.loc[meta["split"].eq("test"),["iso3","week_start"]].reset_index(drop=True)
    if len(meta_test)==len(pred_df):
        pred_df.insert(0,"week_start",meta_test["week_start"])
        pred_df.insert(0,"iso3",meta_test["iso3"])
    pred_df.to_csv(out/f"{name}_test_predictions.csv",index=False)
    pd.DataFrame(hist).to_csv(out/f"{name}_history.csv",index=False)
    torch.save({"state_dict":best_state,"architecture":name,
        "n_features":int(Xtr.shape[-1]),"feature_names":feature_names,
        "sequence_length":int(Xtr.shape[1]),"learning_config":cfg,
        "target_name":"igc_c_future_4w","horizon_weeks":4,
        "target_scaler_mean":float(ys.mean_[0]),"target_scaler_scale":float(ys.scale_[0])},
        out/f"deep_{name}.pt")
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="/kaggle/input/igcc-deep-learning")
    p.add_argument("--output",default="/kaggle/working/igcc_results")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--patience",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    data=Path(a.data); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    z=np.load(data/"sequences_igcc.npz")
    arrays={k:z[k].astype(np.float32) for k in z.files}
    meta=pd.read_csv(data/"sequence_metadata.csv")
    info=json.loads((data/"metadata.json").read_text())
    if arrays["X_train"].ndim!=3: raise ValueError("X_train ha de tenir forma [mostres, temps, predictors].")
    if arrays["X_train"].shape[-1]!=info["n_features"]: raise ValueError("Nombre de predictors incompatible amb metadata.")
    cfg={"epochs":a.epochs,"batch_size":a.batch_size,"patience":a.patience,
         "learning_rate":1e-3,"weight_decay":1e-5,"hidden":64,"d_model":64,
         "heads":4,"layers":2,"dropout":.2,"max_length":128}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device,"| sequences:",{k:len(arrays[k]) for k in ["X_train","X_valid","X_test"]})
    rows=[]
    for arch in ["mlp","gru","lstm","transformer"]:
        print(f"\n=== {arch.upper()} ===")
        rows.append(fit_one(arch,arrays,meta,out,cfg,device,a.seed,info["features"]))
    result=pd.DataFrame(rows).sort_values("rmse")
    result.to_csv(out/"deep_learning_metrics.csv",index=False)
    (out/"run_metadata.json").write_text(json.dumps({"input_metadata":info,"config":cfg,"device":str(device)},indent=2))
    print("\nTEST RESULTS\n",result.to_string(index=False))
    print("\nArtifacts:",out)

if __name__=="__main__": main()
