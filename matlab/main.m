%=== 读取数据 ===%
filename = 'input.csv'; 
data = readtable(filename);

%=== 只保留数值列，去除非传感器字段，如 unit 和 cycle（如有）===%
% excludeCols = {'unit','cycle'}; % 根据你的实际字段命名调整
% colNames = data.Properties.VariableNames;
% keepCols = setdiff(colNames, excludeCols); 
% data = data(:, keepCols);

% 更新列名
colNames = data.Properties.VariableNames;

%=== 参数设置 ===%
pieces = 50;       % 离散化级数
j = 3488;          % 使用多长的时间序列计算传递熵

%=== 转换为矩阵用于 transfer_entropy ===%
results = zeros(length(colNames)); % 初始化传递熵矩阵

for i = 1:length(colNames)
    for k = 1:length(colNames)
        if i ~= k
            X = table2array(data(:, i));
            Y = table2array(data(:, k));
            % 对 X → Y 计算传递熵
            [te, ~] = transfer_entropy(X, Y, pieces, j);
            results(i, k) = te;
        end
    end
end

%=== 写入结果为 CSV 文件 ===%
% output_filename = '传递熵矩阵.csv';
% writematrix(results, output_filename);

%=== 可选：写入带列名的表格（更直观） ===%
T = array2table(results, 'VariableNames', colNames, 'RowNames', colNames);
writetable(T, '传递熵矩阵.csv', 'WriteRowNames', true);
