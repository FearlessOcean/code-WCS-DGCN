% 读取带行列标签的传递熵矩阵
filename = '传递熵矩阵_带标签.csv';
T = readtable(filename, 'ReadRowNames', true);

% 获取变量名作为标签
labels = T.Properties.VariableNames;
values = T{:,:};  % 提取数值矩阵

% 绘制热力图
figure;
heatmap(labels, labels, values, ...
    'Colormap', parula, ...
    'ColorbarVisible', 'on', ...
    'CellLabelColor','none'); % 取消单元格数值显示（可改为'on'）

title('变量之间的传递熵热力图');
xlabel('目标变量');
ylabel('源变量');
