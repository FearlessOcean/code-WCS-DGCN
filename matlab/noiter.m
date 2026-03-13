%计算传递熵
%读取CSV文件
filename = '数据修改实验样本.csv'; % 替换为你的CSV文件名
data = readtable(filename);

% 获取列名称
colNames = data.Properties.VariableNames;

% 设置参数
pieces = 50; % 替换为你需要的离散化份数
j = 3488; % 替换为你需要的时间序列长度
%window_size = 100; % 每次读取的数据组数
%step_size = 30; % 滑动窗口大小
%num_iterations = floor((height(data) - window_size) / step_size) + 1; % 计算迭代次数

%h=waitbar(0,'please wait');

 



% 计算各列之间的传递熵
%for iter = 98:num_iterations
% 计算当前窗口的起始和结束行
%start_row = (iter - 1) * step_size + 1;
%end_row = start_row + window_size - 1;
% 提取当前窗口的数据
window_data = data
    
% 初始化结果存储
results = zeros(length(colNames), length(colNames));
    
% 计算各列之间的传递熵
    for i = 1:length(colNames)
        for k = 1:length(colNames)
            if i ~= k
                X = window_data.(colNames{i});
                Y = window_data.(colNames{k});
                [en_1_2, ~] = transfer_entropy(X, Y, pieces, j);
                results(i, k) = en_1_2;
            end
        end
    end
    
    % 生成输出文件名
output_filename = sprintf('飞机传递熵.csv');
    
    % 将结果写入CSV文件
 writematrix(results, output_filename);
   
m

% 显示结果



