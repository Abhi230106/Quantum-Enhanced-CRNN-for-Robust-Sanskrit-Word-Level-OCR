# ------------------ Imports ------------------
import os, glob, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import random
import matplotlib.pyplot as plt

# Quantum imports
import pennylane as qml
from pennylane.qnn import TorchLayer

# ------------------ Reproducibility ------------------
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ------------------ Dataset ------------------
class OCRDataset(Dataset):
    def __init__(self, imgs, labels, char2idx, transform=None):
        self.samples = []
        self.transform = transform
        self.char2idx = char2idx
        for p in glob.glob(os.path.join(imgs, "*.png")):
            b = os.path.splitext(os.path.basename(p))[0]
            t = os.path.join(labels, b + ".txt")
            if os.path.exists(t):
                self.samples.append((p, t))
        self.samples.sort()

    def __len__(self):
        return len(self.samples)

    def encode_label(self, text):
        enc = [self.char2idx[c] for c in text if c in self.char2idx]
        return enc, len(enc)

    def __getitem__(self, idx):
        p, t = self.samples[idx]
        img = Image.open(p).convert("L")
        if self.transform:
            img = self.transform(img)
        label = open(t, "r", encoding="utf-8").read().strip()
        label_encoded, label_len = self.encode_label(label)
        return img, torch.tensor(label_encoded, dtype=torch.long), label_len

# ------------------ Collate ------------------
def collate_fn(batch):
    imgs, labels, lens = [], [], []
    for img, label, l in batch:
        if l > 0 and label.numel() > 0:
            imgs.append(img)
            labels.append(label)
            lens.append(l)
    if not imgs:
        return torch.tensor([]), torch.tensor([]), torch.tensor([])
    imgs = torch.stack(imgs)
    labels = torch.cat(labels)
    lens = torch.tensor(lens, dtype=torch.long)
    return imgs, labels, lens

# ------------------ Quantum Feature Layer ------------------
n_qubits = 9
n_layers = 3
dev = qml.device("default.qubit", wires=n_qubits)

def quantum_circuit_torch(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (n_layers, n_qubits, 3)}
qlayer = TorchLayer(qml.qnode(dev, interface="torch")(quantum_circuit_torch), weight_shapes)

class QuantumFeatureEncoder(nn.Module):
    def __init__(self, n_qubits=n_qubits, n_layers=n_layers):
        super().__init__()
        self.qlayer = qlayer
        self.n_qubits = n_qubits

    def forward(self, x):
        b = x.size(0)
        flat = x.view(b, -1)[:, :self.n_qubits]
        flat_min = flat.min(dim=1, keepdim=True)[0]
        flat_max = flat.max(dim=1, keepdim=True)[0]
        flat = (flat - flat_min) / (flat_max - flat_min + 1e-8) * np.pi
        return self.qlayer(flat)

# ------------------ Deep CRNN Model ------------------
class CRNN(nn.Module):
    def __init__(self, img_h, nc, nc_out, drop=0.3, n_qubits=n_qubits):
        super().__init__()
        self.quantum = QuantumFeatureEncoder(n_qubits=n_qubits)

        self.cnn = nn.Sequential(
            nn.Conv2d(nc, 64, 3,1,1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(512,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Dropout(drop)
        )

        self.h_out = img_h // 16
        rnn_in = 512 * self.h_out + n_qubits

        self.rnn1 = nn.LSTM(rnn_in, 256, bidirectional=True, batch_first=True)
        self.rnn2 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(512, nc_out)

    def forward(self, x):
        q_feats = self.quantum(x)
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.permute(0,3,1,2).contiguous().view(b, w, c*h)
        q_expand = q_feats.unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat([x, q_expand], dim=2)
        x, _ = self.rnn1(x)
        x = self.drop(x)
        x, _ = self.rnn2(x)
        x = self.drop(x)
        return self.fc(x).log_softmax(2)

# ------------------ Training Function ------------------
def train_model(train_loader, val_loader, CHAR2IDX, img_h=32, epochs=50, lr=1e-3, patience=10):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CRNN(img_h, 1, len(CHAR2IDX)+1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    train_losses, val_losses = [], []
    best_val_loss, patience_counter = float("inf"), 0

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for imgs, labels, lens in train_loader:
            if imgs.numel() == 0: continue
            imgs, labels, lens = imgs.to(device), labels.to(device), lens.to(device)

            optimizer.zero_grad()
            out = model(imgs)
            T = out.size(1)
            input_lengths = torch.full((imgs.size(0),), T, dtype=torch.long, device=device)
            loss = criterion(out.permute(1,0,2), labels, input_lengths, lens)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / max(1, len(train_loader))
        train_losses.append(avg_train_loss)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for imgs, labels, lens in val_loader:
                if imgs.numel() == 0: continue
                imgs, labels, lens = imgs.to(device), labels.to(device), lens.to(device)
                out = model(imgs)
                T = out.size(1)
                input_lengths = torch.full((imgs.size(0),), T, dtype=torch.long, device=device)
                val_loss = criterion(out.permute(1,0,2), labels, input_lengths, lens)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / max(1, len(val_loader))
        val_losses.append(avg_val_loss)

        print(f"Epoch [{epoch+1}/{epochs}] - Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_qcrnn.pth")
            print("✅ Best model saved.")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("⛔ Early stopping.")
                break

    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss", marker='o')
    plt.plot(val_losses, label="Validation Loss", marker='o')
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Training & Validation Loss (Q-CRNN)")
    plt.legend(); plt.grid(True); plt.show()
    return model

# ------------------ Run Training ------------------
img_h = 32
tf = transforms.Compose([
    transforms.Resize((img_h, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dir = r"D:\ABHIRAM\SEM-5\DL\Dataset\unzipped\train"
val_dir   = r"D:\ABHIRAM\SEM-5\DL\Dataset\unzipped\test"

charset = set()
for f in glob.glob(os.path.join(train_dir, "*.txt")):
    charset.update(list(open(f, "r", encoding="utf-8").read().strip()))
CHAR2IDX = {c:i+1 for i,c in enumerate(sorted(charset))}

train_ds = OCRDataset(train_dir, train_dir, CHAR2IDX, tf)
val_ds   = OCRDataset(val_dir, val_dir, CHAR2IDX, tf)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True,  collate_fn=collate_fn)
val_loader   = DataLoader(val_ds,   batch_size=8, shuffle=False, collate_fn=collate_fn)

model = train_model(train_loader, val_loader, CHAR2IDX, img_h=img_h, epochs=50, lr=1e-3, patience=10)
