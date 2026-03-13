% draw_RUL_transfer_entropy.m
% ----------------------------
% 可视化对RUL信息量最大的前5个变量的传递熵箭头图

% 步骤1：读取带标签的传递熵矩阵
filename = '传递熵矩阵_带标签.csv'; % 请确保此CSV是用 writetable 写的
T = readtable(filename, 'ReadRowNames', true);

% 获取标签与矩阵
labels = T.Properties.VariableNames;
values = T{:,:};

% 步骤2：找到RUL索引
rul_idx = find(strcmp(labels, 'RUL'));
if isempty(rul_idx)
    error('找不到 RUL 列，请检查你的列标签是否正确拼写');
end

% 步骤3：提取所有变量对 RUL 的传递熵值
to_rul = values(:, rul_idx);
to_rul(rul_idx) = NaN;  % 排除自身

% 步骤4：找出前5个对 RUL 信息量最大的变量
[sorted_values, sorted_idx] = sort(to_rul, 'descend', 'MissingPlacement', 'last');
top_k = 5;
top_idx = sorted_idx(1:top_k);
top_labels = labels(top_idx);

% 控制台输出结果
fprintf('Top %d 个对 RUL 信息量最大的变量:\n', top_k);
for i = 1:top_k
    fprintf('%s --> RUL: 传递熵 = %.4f\n', labels{top_idx(i)}, to_rul(top_idx(i)));
end

% 步骤5：绘制有向图
sources = top_labels;
targets = repmat({'RUL'}, top_k, 1);
weights = to_rul(top_idx);

% 创建有向图
G = digraph(sources, targets, weights);

% 绘图
figure('Color','w');
h = plot(G, 'Layout','layered', 'EdgeLabel', G.Edges.Weight, ...
         'LineWidth',2, 'ArrowSize', 12);

% 图形美化
h.NodeColor = [0.2 0.6 0.8];
h.EdgeColor = [0.1 0.3 0.9];
title('对 RUL 信息流动最强的变量（传递熵）', 'FontSize', 14);

% 可选：保存图像
% saveas(gcf, 'RUL_transfer_entropy_graph.png')
