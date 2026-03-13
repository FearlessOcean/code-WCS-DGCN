# #K近邻绘制相关图
# import pandas as pd
# import numpy as np
# import networkx as nx
# import matplotlib.pyplot as plt
# from sklearn.neighbors import NearestNeighbors

# # 读取CSV文件
# # file_path = 'input.csv'
# file_path = 'data_no_RUL.csv'

# data = pd.read_csv(file_path)

# # 设置K值
# K = 5

# # 计算每对特征之间的K近邻
# nbrs = NearestNeighbors(n_neighbors=K, algorithm='auto').fit(data.T)
# distances, indices = nbrs.kneighbors(data.T)

# # 创建无向图
# G = nx.Graph()

# # 添加节点
# for i in range(data.shape[1]):
#     G.add_node(i+1)

# # 添加边
# for i in range(indices.shape[0]):
#     for j in range(1, K):
#         G.add_edge(i+1, indices[i, j]+1)

# # 绘制相关图
# plt.figure(figsize=(10, 10))
# pos = nx.spring_layout(G)
# nx.draw_networkx_nodes(G, pos, node_size=500, node_color='skyblue')
# nx.draw_networkx_edges(G, pos, width=2, alpha=0.6)
# nx.draw_networkx_labels(G, pos, font_size=12, font_family='sans-serif')

# plt.title("K-Nearest Neighbors Correlation Graph")
# plt.show()

# # 将无向图保存为dot文件
# save_path='dot//KNN//'
# dot_file_path = save_path+'data_no_RUL.dot'
# nx.drawing.nx_pydot.write_dot(G, dot_file_path)

# print(f"The graph has been saved as {dot_file_path}")



import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import os

# 读取CSV文件
file_path = 'data_no_RUL.csv'
data = pd.read_csv(file_path)

# 设置K值
K = 5

# 计算每对特征之间的K近邻
nbrs = NearestNeighbors(n_neighbors=K, algorithm='auto').fit(data.T)
distances, indices = nbrs.kneighbors(data.T)

# 创建无向图
G = nx.Graph()

# 特征名（X1, X2, ..., Xn）
feature_names = [f"X{i+1}" for i in range(data.shape[1])]

# 添加节点（带label和字体属性）
for name in feature_names:
    G.add_node(name, label=name, fontname="Times-Roman")

# 添加边
for i in range(indices.shape[0]):
    for j in range(1, K):  # 从1开始跳过自己
        source = feature_names[i]
        target = feature_names[indices[i, j]]
        G.add_edge(source, target)

# 绘图（matplotlib 不支持字体设置在节点上，只影响DOT文件）
plt.figure(figsize=(10, 10))
pos = nx.spring_layout(G)
nx.draw_networkx_nodes(G, pos, node_size=500, node_color='skyblue')
nx.draw_networkx_edges(G, pos, width=2, alpha=0.6)
nx.draw_networkx_labels(G, pos, labels={n: n for n in G.nodes}, font_size=12)

plt.title("K-Nearest Neighbors Correlation Graph")
plt.show()

# 保存为DOT文件
save_path = 'dot/KNN/'
os.makedirs(save_path, exist_ok=True)
dot_file_path = os.path.join(save_path, 'data_no_RUL.dot')
nx.drawing.nx_pydot.write_dot(G, dot_file_path)

print(f"The graph has been saved as {dot_file_path}")
