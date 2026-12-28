import argparse, os, re
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

class CharCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, num_filters=128, kernel_size=5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(num_filters, 1)
    def forward(self, x):
        x = self.embedding(x).permute(0, 2, 1)
        x = torch.relu(self.conv(x))
        x = x.max(dim=2).values
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)

class LogLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=16, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(h[-1]).squeeze(-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model_dir", default="/content/drive/MyDrive/DLC_A2/models")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.input)
    cols = {c.lower(): c for c in df.columns}

    if "url" in cols:
        meta = torch.load(os.path.join(args.model_dir, "cnn_meta.pt"), map_location=dev, weights_only=False)
        c2i, L, thr, V = meta["char2idx"], meta["L"], meta["threshold"], meta["vocab_size"]
        model = CharCNN(V).to(dev)
        model.load_state_dict(torch.load(os.path.join(args.model_dir, "cnn.pt"), map_location=dev))
        model.eval()
        urls = df[cols["url"]].fillna("").astype(str)
        X = []
        for u in urls:
            ids = [c2i.get(ch, 1) for ch in u[:L]]
            ids += [0] * max(0, L - len(ids))
            X.append(ids)
        X = torch.tensor(X, dtype=torch.long).to(dev)
        with torch.no_grad():
            scores = torch.sigmoid(model(X)).cpu().numpy()

    elif "events" in cols or "features" in cols:
        ecol = cols.get("events", cols.get("features"))
        meta = torch.load(os.path.join(args.model_dir, "rnn_meta.pt"), map_location=dev, weights_only=False)
        e2i, L, thr, V = meta["ev2idx"], meta["L"], meta["threshold"], meta["vocab_size"]
        model = LogLSTM(V).to(dev)
        model.load_state_dict(torch.load(os.path.join(args.model_dir, "rnn.pt"), map_location=dev))
        model.eval()
        seqs = df[ecol].fillna("").astype(str)
        enc, lens = [], []
        for s in seqs:
            tokens = [t for t in re.split(r"[,\s]+", s.strip()) if t][:L]
            ids = [e2i.get(t, 1) for t in tokens] or [1]
            enc.append(torch.tensor(ids, dtype=torch.long))
            lens.append(len(ids))
        pad = pad_sequence(enc, batch_first=True, padding_value=0).to(dev)
        lens = torch.tensor(lens, dtype=torch.long).to(dev)
        with torch.no_grad():
            scores = torch.sigmoid(model(pad, lens)).cpu().numpy()
    else:
        raise ValueError(f"CSV must contain 'url' or 'events' column. Found: {list(df.columns)}")

    df["score"] = np.clip(scores, 0, 1)
    df["alert"] = (scores >= thr).astype(int)
    df.to_csv(args.output, index=False)
    print(f"Scored {len(df)} rows -> {args.output} (threshold={thr:.4f})")

if __name__ == "__main__":
    main()