import pandas as pd
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pydot
import os

# 1. Label Generation Function
def get_label(rul):
    if 65 <= rul <= 79: return 0
    if 51 <= rul < 65: return 1
    if 37 <= rul < 51: return 2
    if 23 <= rul < 37: return 3
    if 9 <= rul < 23: return 4
    return -1

# 2. Data Loading and Graph Construction
def load_graph_data(dot_path, weights_path, data_path):
    # Load .dot file
    (graph,) = pydot.graph_from_dot_file(dot_path)
    edges = []
    for edge in graph.get_edges():
        u = int(edge.get_source().strip('"')) - 1
        v = int(edge.get_destination().strip('"')) - 1
        edges.append((u, v))
    
    num_nodes = 32 # Based on prompt (1-32)
    adj = np.zeros((num_nodes, num_nodes))
    for u, v in edges:
        adj[u, v] = 1.0
        
    # Load Weights
    weights_df = pd.read_csv(weights_path)
    # The weights.csv has headers (Row, alt, Mach, ... RUL)
    # We need to extract the numeric weight matrix (excluding headers and the Row column)
    weight_matrix = weights_df.iloc[:, 1:].values.astype(float)
    
    # Validation and Clipping: If weight_matrix is larger (e.g., 34x34), clip to 32x32
    if weight_matrix.shape[0] > num_nodes:
        weight_matrix = weight_matrix[:num_nodes, :num_nodes]
    
    adj_weighted = adj * weight_matrix
    
    # Load Sensor Data
    df = pd.read_csv(data_path)
    # Target RUL is in the last column
    labels = df.iloc[:, -1].apply(get_label).values
    # Features are all columns except the last (RUL)
    features_raw = df.iloc[:, :-1].values
    
    # --- Optimization: Data Normalization (Z-Score) ---
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = scaler.fit_transform(features_raw)
    
    # Validation: DOT says 32 nodes, index 31 is target, so 31 feature nodes (0-30)
    # features shape is (N, 32)
    
    return adj_weighted, features, labels

# 3. DGCN Layer Implementation
class DGCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, adj_weighted):
        super(DGCNLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Prepare In-degree and Out-degree normalization
        adj = torch.FloatTensor(adj_weighted)
        
        # In-degree normalization: D_in^-1 * A
        d_in = torch.sum(adj, dim=0)
        d_in_inv = torch.pow(d_in + 1e-9, -1)
        self.adj_in = adj * d_in_inv.unsqueeze(0)
        
        # Out-degree normalization: D_out^-1 * A.T
        d_out = torch.sum(adj, dim=1)
        d_out_inv = torch.pow(d_out + 1e-9, -1)
        self.adj_out = adj.t() * d_out_inv.unsqueeze(0)
        
        self.weight_in = nn.Parameter(torch.randn(in_channels, out_channels))
        self.weight_out = nn.Parameter(torch.randn(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
    def forward(self, x):
        # x: (Batch, Num_Nodes, Feature_Dim)
        # We need to broadcast adj over batch
        # H_in = (D_in^-1 * A) @ X @ W_in
        # H_out = (D_out^-1 * A^T) @ X @ W_out
        
        # Torch bmm for batch matrix multiplication
        # adj_in: (N, N), x: (B, N, F)
        out_in = torch.matmul(self.adj_in.to(x.device), x) @ self.weight_in
        out_out = torch.matmul(self.adj_out.to(x.device), x) @ self.weight_out
        
        return torch.relu(out_in + out_out + self.bias)

# 4. DGCN Model
class DGCNModel(nn.Module):
    def __init__(self, num_nodes, feature_dim, hidden_dim, num_classes, adj_weighted):
        super(DGCNModel, self).__init__()
        self.layer1 = DGCNLayer(feature_dim, hidden_dim, adj_weighted)
        self.layer2 = DGCNLayer(hidden_dim, hidden_dim, adj_weighted)
        
        self.fc = nn.Sequential(
            nn.Linear(num_nodes * hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x: (Batch, Num_Nodes, Feature_Dim)
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.view(x.size(0), -1) # Flatten
        return self.fc(x)

# 5. Dataset Class
class FaultDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features).unsqueeze(-1) # (N_samples, 31, 1)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# 6. Main Training Loop
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Paths
    WCS_DIR = "/home/ocean/WCS"
    dot_path = os.path.join(WCS_DIR, "causal_graph.dot")
    weights_path = os.path.join(WCS_DIR, "weights.csv")
    data_path = os.path.join(WCS_DIR, "data.csv")
    
    # Load Data
    adj_w, feats, labels = load_graph_data(dot_path, weights_path, data_path)
    
    # Filter valid labels (ignore -1 if any)
    mask = labels != -1
    feats, labels = feats[mask], labels[mask]
    
    # Create Dataset and Loader
    dataset = FaultDataset(feats, labels)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_db, test_db = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_db, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_db, batch_size=32, shuffle=False)
    
    # Initialize Model
    # Note: num_nodes in model must match adj_w
    model = DGCNModel(num_nodes=32, feature_dim=1, hidden_dim=64, num_classes=5, adj_weighted=adj_w).to(device)
    # --- Optimization: Learning Rate Scheduler and Weight Decay ---
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()
    
    # Training
    epochs = 50
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for b_x, b_y in train_loader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            # Input shape: b_x is (Batch, 32, 1) if data.csv has 33 cols (32 features + 1 label)
            # The model expects (Batch, 32, 1) matching num_nodes=32
            
            optimizer.zero_grad()
            output = model(b_x)
            loss = criterion(output, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # --- Update Scheduler ---
        scheduler.step(total_loss)
            
        # Evaluation
        model.eval()
        correct = 0
        with torch.no_grad():
            for b_x, b_y in test_loader:
                b_x, b_y = b_x.to(device), b_y.to(device)
                output = model(b_x)
                pred = output.argmax(dim=1)
                correct += (pred == b_y).sum().item()
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Acc: {correct/len(test_db):.4f}")

    print("Training finished.")
