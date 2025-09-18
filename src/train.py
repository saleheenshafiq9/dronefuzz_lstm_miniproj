import os, json, joblib, numpy as np, torch
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from .model import LSTMAE, AttentiveBiLSTMClassifier, FocalLoss
from .utils import make_windows
import torch.nn as nn
import torch.optim as optim



def train_oracle(M: np.ndarray, window_size: int, out_dir: str, config: Dict):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # windows
    X = make_windows(M, window_size)   # (N,T,F)
    scaler = MinMaxScaler()
    F = X.shape[-1]
    Xs = scaler.fit_transform(X.reshape(-1, F)).reshape(X.shape)
    # save scaler
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    # optional labels
    labels_path = os.path.join(out_dir, "dataset", "labels.npy")
    y = None
    if os.path.exists(labels_path):
        y = np.load(labels_path).astype(np.float32)
        if len(y) != Xs.shape[0]:
            print("[WARN] labels.npy length mismatch; ignoring labels.")
            y = None

    batch_size = config.get("batch_size", 32)
    epochs = config.get("epochs", 20)
    lr = config.get("learning_rate", 3e-4)
    mode = config.get("mode","classifier")
    model_path = os.path.join(out_dir, "model.pt")
    meta = {"window_size": window_size, "features": F}

    Xt = torch.from_numpy(Xs).float().to(device)

    if (mode=="classifier") and (y is not None):
        print("[INFO] Training classifier (labels provided).")
        yt = torch.from_numpy(y).float().to(device)
        Xtr, Xva, ytr, yva = train_test_split(Xt.cpu().numpy(), yt.cpu().numpy(), test_size=0.2, random_state=42)
        Xtr, Xva = torch.from_numpy(Xtr).float().to(device), torch.from_numpy(Xva).float().to(device)
        ytr, yva = torch.from_numpy(ytr).float().to(device), torch.from_numpy(yva).float().to(device)

        k_aux = min(4, F)
        model = AttentiveBiLSTMClassifier(n_features=F,
                                          hidden=config.get("classifier",{}).get("hidden",128),
                                          n_layers=config.get("classifier",{}).get("layers",1),
                                          k_aux=k_aux).to(device)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        bce = FocalLoss(alpha=config.get("classifier",{}).get("focal_alpha",0.25),
                        gamma=config.get("classifier",{}).get("focal_gamma",2.0))
        mse = nn.MSELoss()

        def batches(Xb, yb, bs=batch_size):
            N = Xb.shape[0]
            idx = np.random.permutation(N)
            for i in range(0, N, bs):
                j = idx[i:i+bs]
                yield Xb[j], yb[j]

        for ep in range(epochs):
            model.train(); run=0.0
            for xb, yb in batches(Xtr, ytr):
                logits, aux, _ = model(xb)
                aux_tgt = xb.mean(dim=1)[:, :k_aux]
                loss = bce(logits, yb) + 0.2*mse(aux, aux_tgt)
                opt.zero_grad(); loss.backward(); opt.step()
                run += loss.item()*xb.size(0)
            model.eval()
            with torch.no_grad():
                v_logits, v_aux, _ = model(Xva)
                v_loss = bce(v_logits, yva) + 0.2*mse(v_aux, Xva.mean(dim=1)[:, :k_aux])
                v_prob = torch.sigmoid(v_logits).mean().item()
            print(f"[CLS] epoch {ep+1}/{epochs} train_loss={run/max(1,len(Xtr)):.5f} val_loss={v_loss:.5f} val_prob_mean={v_prob:.3f}")

        # temperature scaling (grid)
        with torch.no_grad():
            v_logits, _, _ = model(Xva)
        best_T, best_bce = 1.0, 1e9
        for t in np.linspace(0.5, 2.0, 10):
            p = torch.sigmoid(v_logits / t)
            b = nn.functional.binary_cross_entropy(p, yva.unsqueeze(-1))
            if b.item() < best_bce:
                best_bce, best_T = b.item(), float(t)
        # choose threshold to bound FP on normals
        probs = torch.sigmoid(v_logits / best_T).cpu().numpy().ravel()
        val_norm = probs[(yva.cpu().numpy()==0)]
        thr = float(np.quantile(val_norm, config.get("fp_quantile",0.99))) if val_norm.size else 0.7
        thr = float(np.clip(thr, config.get("thr_min",0.5), config.get("thr_max",0.95)))
        torch.save(model.state_dict(), model_path)
        meta.update({"mode":"classifier","temp_T":best_T,"prob_threshold":thr})
        with open(os.path.join(out_dir,"meta.json"),"w") as f: json.dump(meta,f,indent=2)
        return model, scaler, meta

    # Fallback: AE
    print("[INFO] Training autoencoder (no labels).")
    model = LSTMAE(seq_len=window_size, n_features=F,
                   hidden_size_enc=config.get("ae",{}).get("hidden_enc",64),
                   hidden_size_dec=config.get("ae",{}).get("hidden_dec",64)).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    Xtr, Xva = train_test_split(Xt.cpu().numpy(), test_size=0.2, random_state=42)
    Xtr, Xva = torch.from_numpy(Xtr).float().to(device), torch.from_numpy(Xva).float().to(device)
    for ep in range(epochs):
        model.train(); run=0.0
        for i in range(0, Xtr.shape[0], batch_size):
            xb = Xtr[i:i+batch_size]
            opt.zero_grad(); out = model(xb); loss = mse(out, xb); loss.backward(); opt.step()
            run += loss.item()*xb.size(0)
        model.eval()
        with torch.no_grad():
            outv = model(Xva); vloss = mse(outv, Xva).item()
        print(f"[AE ] epoch {ep+1}/{epochs} train_loss={run/max(1,len(Xtr)):.6f} val_loss={vloss:.6f}")
    with torch.no_grad():
        pred = model(Xva)
        err = torch.mean(torch.abs(Xva - pred), dim=(1,2))
    mu, sd = err.mean().item(), err.std().item()
    torch.save(model.state_dict(), model_path)
    meta.update({"mode":"autoencoder","err_mu":mu,"err_sd":sd,"err_min":mu-2*sd,"err_max":mu+2*sd})
    with open(os.path.join(out_dir,"meta.json"),"w") as f: json.dump(meta,f,indent=2)
    return model, scaler, meta
