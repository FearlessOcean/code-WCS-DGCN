import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.preprocessing import StandardScaler
import os
import datetime

# 1. Label Generation Function
def get_label(rul):
    if 65 <= rul <= 79: return 0
    if 51 <= rul < 65: return 1
    if 37 <= rul < 51: return 2
    if 23 <= rul < 37: return 3
    if 9 <= rul < 23: return 4
    return -1

# 2. DGCN Layer Implementation
class DGCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, adj_weighted):
        super(DGCNLayer, self).__init__()
        adj = torch.FloatTensor(adj_weighted)
        d_in = torch.sum(adj, dim=0)
        d_in_inv = torch.pow(d_in + 1e-9, -1)
        self.adj_in = adj * d_in_inv.unsqueeze(0)
        d_out = torch.sum(adj, dim=1)
        d_out_inv = torch.pow(d_out + 1e-9, -1)
        self.adj_out = adj.t() * d_out_inv.unsqueeze(0)
        self.weight_in = nn.Parameter(torch.randn(in_channels, out_channels))
        self.weight_out = nn.Parameter(torch.randn(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
    def forward(self, x):
        out_in = torch.matmul(self.adj_in.to(x.device), x) @ self.weight_in
        out_out = torch.matmul(self.adj_out.to(x.device), x) @ self.weight_out
        return torch.relu(out_in + out_out + self.bias)

# 3. DGCN Model
class DGCNModel(nn.Module):
    def __init__(self, num_nodes, feature_dim, hidden_dim, num_classes, adj_weighted):
        super(DGCNModel, self).__init__()
        self.layer1 = DGCNLayer(feature_dim, hidden_dim, adj_weighted)
        self.layer2 = DGCNLayer(hidden_dim, hidden_dim, adj_weighted)
        self.fc = nn.Sequential(
            nn.Linear(num_nodes * hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 4. Dataset
class FaultDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features).unsqueeze(-1)
        self.labels = torch.LongTensor(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.features[idx], self.labels[idx]

# 5. Correct Edge List
edge_list = [
 (0, 1), (1, 5), (1, 18), (3, 2), (3, 13), (3, 30),
 (4, 0), (4, 2), (4, 3), (4, 7), (4, 11), (4, 16), (4, 18),
 (5, 15), (5, 18), (6, 29), (7, 3), (7, 5), (7, 15), (7, 28),
 (8, 14), (9, 12), (9, 20), (9, 31), (10, 8), (11, 10), (11, 27),
 (12, 20), (13, 12), (13, 19), (14, 0), (14, 9), (15, 2),
 (16, 0), (16, 6), (16, 7), (16, 21), (16, 28), (17, 29), (17, 30),
 (18, 3), (18, 6), (18, 31), (19, 20), (20, 17),
 (21, 1), (21, 11), (21, 14), (21, 27), (21, 31), (22, 26),
 (23, 4), (23, 9), (23, 16), (23, 21), (23, 26), (23, 28),
 (24, 4), (24, 7), (24, 13), (24, 16), (24, 17), (25, 10), (25, 12), (25, 27),
 (26, 5), (26, 10), (26, 13), (26, 14), (26, 17), (27, 26),
 (28, 1), (28, 9), (28, 11), (28, 21), (28, 29), (29, 30), (31, 6), (31, 15),
 (22, 23), (23, 22), (22, 24), (24, 22), (24, 25), (25, 24)
]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WCS_DIR = "/home/ocean/WCS"
    
    # Setup TensorBoard
    log_dir = "runs/wcs_experiment_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logging to: {log_dir}")
    
    # Load Data
    df = pd.read_csv(os.path.join(WCS_DIR, "data.csv"))
    labels = df.iloc[:, -1].apply(get_label).values
    features_raw = df.iloc[:, :-1].values
    mask = labels != -1
    features_raw, labels = features_raw[mask], labels[mask]
    scaler = StandardScaler()
    features = scaler.fit_transform(features_raw)
    
    # Adj Matrix
    num_nodes = 32
    adj = np.zeros((num_nodes, num_nodes))
    for u, v in edge_list:
        if u < num_nodes and v < num_nodes: adj[u, v] = 1.0
    weights_df = pd.read_csv(os.path.join(WCS_DIR, "weights.csv"))
    weight_matrix = weights_df.iloc[0:32, 1:33].values.astype(float)
    adj_weighted = adj * weight_matrix
    
    # Training
    dataset = FaultDataset(features, labels)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_db, test_db = torch.utils.data.random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_db, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_db, batch_size=64, shuffle=False)
    
    model = DGCNModel(num_nodes=32, feature_dim=1, hidden_dim=128, num_classes=5, adj_weighted=adj_weighted).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Starting training on {device}...")
    for epoch in range(100):
        model.train()
        total_loss = 0
        for b_x, b_y in train_loader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            optimizer.zero_grad()
            output = model(b_x)
            loss = criterion(output, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        model.eval()
        correct = 0
        with torch.no_grad():
            for b_x, b_y in test_loader:
                b_x, b_y = b_x.to(device), b_y.to(device)
                output = model(b_x)
                pred = output.argmax(dim=1)
                correct += (pred == b_y).sum().item()
        
        acc = correct / test_size
        scheduler.step(acc)
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('Accuracy/test', acc, epoch)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch+1}/100 | Loss: {avg_loss:.4f} | Acc: {acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    writer.close()
    torch.save(model.state_dict(), "wcs_dgcn_model_final.pth")
    print("Training Complete.")
