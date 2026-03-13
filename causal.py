#因果关系发现
import os
import pydot
import sys
import io
from causallearn.utils.GraphUtils import GraphUtils
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from causallearn.search.ScoreBased.GES import ges
from causallearn.score.LocalScoreFunction import local_score_bic



#读取csv文件
df = pd.read_csv('F:\causal\causal-learn-main\data_no_RUL_2w.csv', header=0)

# 去除可能的空格并尝试转换为 float
# df = df.applymap(lambda x: str(x).strip())  # 去除每个元素的前后空格
# df = df.apply(pd.to_numeric, errors='raise')  # 转换为 float，若失败会报错

Record = ges(df, 'local_score_BIC', maxP=2)

# 将因果关系图转换为Pydot对象
pyd = GraphUtils.to_pydot(Record['G'])

dot_file_path = "2026214.dot"
#保存因果发现结果为dot文件在根目录

pyd.write_dot(dot_file_path)

tmp_png = pyd.create_png(f="png")
fp = io.BytesIO(tmp_png)
img = mpimg.imread(fp, format='png')
plt.axis('off')
plt.imshow(img)
plt.show()
"""
#print(Record)
"""
