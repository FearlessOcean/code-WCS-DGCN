import os

# 设置 Graphviz 路径（根据实际安装路径调整）


#读取dot文件作图
from graphviz import Source
import networkx as nx
from networkx.drawing.nx_pydot import read_dot, write_dot
import pydot

KNN_save_path='dot//KNN//'

causal_save_path='dot//causal//'

knn_dot_name='data_no_RUL'+'.dot'
causal_dot_name='data_no_RUL_2w'+'.dot'

KNN_input_path = KNN_save_path+knn_dot_name  # 替换为你的文件路径
causal_input_path=causal_save_path+causal_dot_name
# input_path = 'dot\\' + file_name  # 替换为你的文件路径
input_path=causal_input_path

# 使用 pydot 渲染图形并显示
graph = pydot.graph_from_dot_file(input_path)[0]
graph.write_raw(input_path)
s = Source.from_file(input_path)
s.view()


