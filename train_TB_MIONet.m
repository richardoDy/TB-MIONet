

% 说明：这一版中主要变动网络直接输出光强而非实部和虚部，只输出靶面光强分布
% 修改方法：首先将导入数据中的Lable数据实部虚部转换为光强，相应的网络输出大小改为1维
% 一个主干网络+两个分支网络，采用CNN-全连接方式编码初始光强
%% 一、加载数据
clear; clc; close all;
tic
parallel.gpu.enableCUDAForwardCompatibility(true);
addpath('models');
addpath('utils');

folderPath = 'sample_data';
% 获取所有 .mat 文件
files = dir(fullfile(folderPath, '*.mat'));
if isempty(files)
    error('文件夹中没有 .mat 文件');
end

num_cases = length(files);
fprintf('找到 %d 个案例文件\n', num_cases);
% 预分配存储所有采样点的动态数组（将逐步追加）
all_coords0 = [];     % 所有采样点的坐标 (total_samples × 4)
all_labels = [];      % 所有采样点的标签 (total_samples × 2)
all_indices = [];     % 每个采样点对应的案例索引 (total_samples × 1)
all_coords_test0 = [];     % 所有采样点的坐标 (total_samples × 4)
all_labels_test = [];      % 所有采样点的标签 (total_samples × 2)
all_indices_test = [];     % 每个采样点对应的案例索引 (total_samples × 1)

num_testcase = 40;
A0_all = zeros(64, 64, 2 , num_cases-num_testcase-1, 'single');
N_all = zeros(num_cases-num_testcase-1, 1, 'single');
Z_all = zeros(num_cases-num_testcase-1, 1, 'single');
beta_all = zeros(num_cases-num_testcase-1, 1, 'single');
NF_all = zeros(num_cases-num_testcase-1, 1, 'single');
v_all = zeros(num_cases-num_testcase-1, 1, 'single');

k1 = 0;
% 循环加载所有文件
max_points_per_case = 2000;   % 可根据需要调整

for i = 1:num_cases
    filename = fullfile(folderPath, files(i).name);
    data = load(filename);
    % ---- 降采样 A0 ----
    A0_real_full = data.A0_real;
    A0_imag_full = data.A0_imag;
    A0_real_sub = A0_real_full(1:4:end,1:4:end);
    A0_imag_sub = A0_imag_full(1:4:end,1:4:end);
    A0_img = cat(3, A0_real_sub, A0_imag_sub);
    % ---- 采样点子采样（每个案例固定 max_points_per_case 个点）----
    Ns = size(data.sample_coords, 1);
    if Ns > max_points_per_case
        % 随机选取 max_points_per_case 个索引
        idx_keep = randperm(Ns, max_points_per_case);
    else
        idx_keep = 1:Ns;
    end
    sub_coords = data.sample_coords(idx_keep, :);
    sub_labels = (data.sample_label_real(idx_keep)).^2 + (data.sample_label_imag(idx_keep)).^2;
    sub_indices = i * ones(length(idx_keep), 1);
    
    % 根据文件顺序决定放入训练集还是测试集（原始划分逻辑不变）
    if num_cases - i > 40   % 训练集
        A0_all(:,:,:,i) = A0_img;
        N_all(i,1) = data.N_fG;
        Z_all(i,1) = data.params.z0;
        % beta_all(i,1) = data.beta;
        beta_all(i,1) = data.params.z0*data.params.alpha;
        NF_all(i,1) = 2*pi/data.params.lambda * data.params.w0^2 / data.params.z0;
        v_all(i,1) = data.params.v;
        all_coords0 = [all_coords0; sub_coords];
        all_labels = [all_labels; sub_labels];
        all_indices = [all_indices; sub_indices];
    else   % 测试集
        k1 = k1 + 1;
        A0_all_test(:,:,:,k1) = A0_img;
        N_test(k1,1) = data.N_fG;
        Z_test(k1,1) = data.params.z0;
        % beta_test(k1,1) = data.beta;
        beta_test(k1,1) = data.params.z0*data.params.alpha;
        NF_test(k1,1) = 2*pi/data.params.lambda * data.params.w0^2 / data.params.z0;
        v_test(k1,1) = data.params.v;
        all_coords_test0 = [all_coords_test0; sub_coords];
        all_labels_test = [all_labels_test; sub_labels];
        all_indices_test = [all_indices_test; k1 * ones(length(idx_keep), 1)];  % 注意索引改为 k1
    end
end

total_samples = size(all_coords0, 1);
total_samples_test = size(all_coords_test0, 1);
fprintf('所有文件加载完成，训练样本数: %d\n', total_samples);
fprintf('所有文件加载完成，测试样本数: %d\n', total_samples_test);
all_labels = log10(all_labels+(1e-12));
all_coords = all_coords0(:,[1 2 4]);
all_labels_test = log10(all_labels_test+(1e-12));
all_coords_test = all_coords_test0(:,[1 2 4]);
clear all_coords0 all_coords_test0;
%% 二、划分数据，初始化
%1.随机顺序
idx_learning = randperm(total_samples); %数据索引随机打乱
idxtest_rand = randperm(total_samples_test);

%2.训练数据
coords_learning = all_coords(idx_learning,:);
labels_learning = all_labels(idx_learning,:);
indices_learning = all_indices(idx_learning,:);
% 测试数据集，坐标、输出标签、对应标签的索引（为了匹配分支网络输入源）
coords_test = all_coords_test(idxtest_rand,:);
labels_test = all_labels_test(idxtest_rand,:);
indices_test = all_indices_test(idxtest_rand,:);

% 训练数据归一
%1. 标签
mean_labels = mean(labels_learning);
std_labels = std(labels_learning);
labels_learning = (labels_learning-mean_labels)./std_labels;

%2. 坐标
mean_coords = mean(coords_learning);
std_coords = std(coords_learning);
coords_learning = (coords_learning-mean_coords)./std_coords;

%3. 参数N beta
learning_cases = [N_all, beta_all, NF_all];
mean_cases = mean(learning_cases);
std_cases = std(learning_cases);
learning_cases = (learning_cases-mean_cases)./std_cases;

% 测试据归一化
labels_test = (labels_test-mean_labels)./std_labels;
coords_test = (coords_test-mean_coords)./std_coords;
test_cases = [N_test, beta_test, NF_test];
test_cases = (test_cases-mean_cases)./std_cases;

%% 三、构建MIONet网络
num_rank0 = 300; %秩  
m = 1; %输出维度，光强
num_rank = m*num_rank0; %秩  

% 主干网络
numHiddenUnits = 300;
numLayers = 3;
layers = [featureInputLayer(3, 'Name', 'input_t')]; % x,y,z,t
for i = 1:numLayers
    layers = [layers
        fullyConnectedLayer(numHiddenUnits, 'Name', sprintf('fc_t%d', i))
        leakyReluLayer('Name', sprintf('tanh_t%d', i))];
end
layers = [layers
    fullyConnectedLayer(num_rank, 'Name', 'output_t')];
net_trunk = dlnetwork(layers);
net_trunk = dlupdate(@gpuArray,net_trunk);

% 分支网络1，输入
inputSize = [64, 64, 2];   % 64x64 → 128x128 → 256x256
layers_b1 = [
    imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')
    % 卷积块 1
    convolution2dLayer(3, 8, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    leakyReluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
    % 卷积块 2
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    leakyReluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    % 卷积块 3 (增加通道数)
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    leakyReluLayer('Name', 'relu3')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')  % 如果尺寸允许
    % 额外的卷积块 4
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    leakyReluLayer('Name', 'relu4')
    globalAveragePooling2dLayer('Name', 'gap')
    % 全连接层部分可以设计为多层
    fullyConnectedLayer(300, 'Name', 'fc1')
    leakyReluLayer('Name', 'relu_fc1')
    % dropoutLayer(0.3, 'Name', 'drop1')
    fullyConnectedLayer(300, 'Name', 'fc2')
    leakyReluLayer('Name', 'relu_fc2')
    fullyConnectedLayer(300, 'Name', 'fc3')
    leakyReluLayer('Name', 'relu_fc3')
    fullyConnectedLayer(num_rank, 'Name', 'fc_out')
    ];
net_branch1 = dlnetwork(layers_b1);
net_branch1 = dlupdate(@gpuArray,net_branch1);

% 分支网络2，输入
numHiddenUnits = 300;
numLayers = 3;
num_barch2 = 3;
layers = [featureInputLayer(num_barch2, 'Name', 'input_t')]; % x,y,z,t
for i = 1:numLayers
    layers = [layers
        fullyConnectedLayer(numHiddenUnits, 'Name', sprintf('fc_t%d', i))
        leakyReluLayer('Name', sprintf('tanh_t%d', i))];
end
layers = [layers
    fullyConnectedLayer(num_rank, 'Name', 'output_t')];
net_branch2 = dlnetwork(layers);
net_branch2 = dlupdate(@gpuArray,net_branch2);

%% 四、网络训练循环
numEpochs = 60000; %循环数
batchSize = 512; %批次大小
lossHistory = zeros(numEpochs,1);
T0 = 10001;
initial_lr = 1e-3;
min_lr = 1e-6;
%网络参数存放
averageGrad = struct('branch1', [], 'branch2', [], 'trunk', [], 'bias', []);
averageSqGrad = struct('branch1', [], 'branch2', [], 'trunk', [], 'bias', []);

%偏置
bias = dlarray(gpuArray(0.0), 'CB');
%循环
tic
%%
lossHistory_vi = [];
for epoch = 1:numEpochs
    % 采样批次
    delta = 0.05;
    idx_epoch  = randperm(total_samples, batchSize);
    epoch_coords = coords_learning(idx_epoch,:)';
    epoch_labels = labels_learning(idx_epoch,:)';

    % noise_std_label = 0.05;
    % epoch_labels0 = epoch_labels + noise_std_label * randn(size(epoch_labels), 'single');
    epoch_indices = indices_learning(idx_epoch);
    epoch_coords_dl = gpuArray(dlarray(epoch_coords,'CB'));
    epoch_labels_dl = gpuArray(dlarray(epoch_labels,'CB'));
    branch1_data = zeros(64,64,2,batchSize);
    branch2_data = zeros(num_barch2,batchSize);

    for i3 = 1:batchSize
        ran = epoch_indices(i3);
        branch1_data(:,:,:,i3) = A0_all(:,:,:,ran);
        branch2_data(:,i3) = learning_cases(ran,:);
    end
    % branch1_data = branch1_data + noise_std_label * randn(size(branch1_data));
    % branch2_data = branch2_data + noise_std_label * randn(size(branch2_data));

    epoch_branch1_dl = gpuArray(dlarray(branch1_data, 'SSCB'));
    epoch_branch2_dl = gpuArray(dlarray(branch2_data,'CB'));

    [loss, grads] = dlfeval(@modelLoss, net_branch1, net_branch2, net_trunk, ...
        bias, epoch_coords_dl, epoch_labels_dl, epoch_branch1_dl, epoch_branch2_dl,num_rank0,m,delta);

    % Adam优化
    if mod(epoch, 10001) == 0
        initial_lr = initial_lr * 0.8;  % 先考虑统一学习率
        min_lr = min_lr*0.8;
    end
    
    learnRate = cosine_annealing_restart(epoch, T0, initial_lr, min_lr);

    [net_branch1, averageGrad.branch1, averageSqGrad.branch1] = ...
        adamupdate(net_branch1, grads.branch1, ...
        averageGrad.branch1, averageSqGrad.branch1, epoch, learnRate);

    [net_branch2, averageGrad.branch2, averageSqGrad.branch2] = ...
        adamupdate(net_branch2, grads.branch2, ...
        averageGrad.branch2, averageSqGrad.branch2, epoch, learnRate);

    [net_trunk, averageGrad.trunk, averageSqGrad.trunk] = ...
        adamupdate(net_trunk, grads.trunk, ...
        averageGrad.trunk, averageSqGrad.trunk, epoch, learnRate);
    bias = bias - 2*learnRate * grads.bias;
    % 记录损失
    lossHistory(epoch) = loss;
    % lossMseHistory(epoch) = loss_mse;
    if mod(epoch, 200) == 0 || epoch == 1
    
        figure(1)
        plot(log10(lossHistory),'k');hold on;
        fprintf('Epoch %5d | LR %.4e | Loss: %.4e\n', epoch, learnRate, loss);
        drawnow;
        t2 = toc;
        fprintf('前【Epoch %5d】，共耗时【t2 = %.4f】\n',epoch,t2);
        
        idx_epoch  = randperm(total_samples_test, 256);
        epoch_coords = coords_test(idx_epoch,:)';
        epoch_labels = labels_test(idx_epoch,:)';
        epoch_indices = indices_test(idx_epoch);
        epoch_coords_dl = gpuArray(dlarray(epoch_coords,'CB'));
        epoch_labels_dl = gpuArray(dlarray(epoch_labels,'CB'));
        branch1_data = zeros(64,64,2,256);
        branch2_data = zeros(num_barch2,256);
        for i3 = 1:256
            ran = epoch_indices(i3);
            branch1_data(:,:,:,i3) = A0_all_test(:,:,:,ran);
            branch2_data(:,i3) = test_cases(ran,:);
        end
        epoch_branch1_dl = gpuArray(dlarray(branch1_data, 'SSCB'));
        epoch_branch2_dl = gpuArray(dlarray(branch2_data,'CB'));
        [loss_vi, grads] = dlfeval(@modelLoss, net_branch1, net_branch2, net_trunk, ...
            bias, epoch_coords_dl, epoch_labels_dl, epoch_branch1_dl, epoch_branch2_dl,num_rank0,m,delta);
       
        lossHistory_vi = [lossHistory_vi loss_vi];
        loss_vi = double(extractdata(loss_vi));
        % loss_vi2 = [loss_vi2,double(extractdata(loss_mse2))];


        scatter(epoch,log10(loss_vi),'red','filled')
        drawnow;
        fprintf('验证集损失: %.4e\n', loss_vi);
    end
end

%% 五、测试
batchSize = 41000;
idx_epoch_test  = randperm(41000, batchSize)+41000;
epoch_coords = coords_test(idx_epoch_test,:)';
epoch_labels = labels_test(idx_epoch_test,:)';
epoch_indices = indices_test(idx_epoch_test);

test_coords_dl = gpuArray(dlarray(epoch_coords,'CB'));
test_labels_dl = gpuArray(dlarray(epoch_labels,'CB'));

branch1_data = zeros(64,64,2,batchSize);
branch2_data = zeros(num_barch2,batchSize);

for i3 = 1:batchSize
    ran = epoch_indices(i3);
    branch1_data(:,:,:,i3) = A0_all_test(:,:,:,ran);
    branch2_data(:,i3) = test_cases(ran,:);
end

epoch_branch1_dl = gpuArray(dlarray(branch1_data,'SSCB'));
epoch_branch2_dl = gpuArray(dlarray(branch2_data,'CB'));

Y_pred = mionet_predict_v2(net_branch1, net_branch2, net_trunk, bias, epoch_branch1_dl, epoch_branch2_dl, test_coords_dl,num_rank0, m);
Y_pred = gather(double(extractdata(Y_pred)));
test_labels_dl = gather(double(extractdata(test_labels_dl)));

Y_pred = Y_pred*std_labels+mean_labels;
test_labels_dl = test_labels_dl*std_labels+mean_labels;
% % MSE = mean((Y_pred-test_labels_dl).^2, 'all')
% figure
% scatter((10.^Y_pred),(10.^test_labels_dl),'filled')
% hold on ; plot(0:0.01:200,0:0.01:200); 
% nMSE = sum(((10.^Y_pred)-(10.^test_labels_dl)).^2)/sum((10.^test_labels_dl).^2)
scatter(Y_pred,test_labels_dl,'filled')
hold on ; plot(-3:0.01:3,-3:0.01:3); 
nMSE = sum(((Y_pred)-(test_labels_dl)).^2)/sum((test_labels_dl).^2)

%% liu、测试
batchSize = 1000;
idx_epoch_test  = randperm(total_samples, batchSize);
epoch_coords = coords_learning(idx_epoch_test,:)';
epoch_labels = labels_learning(idx_epoch_test,:)';
epoch_indices = indices_learning(idx_epoch_test);

test_coords_dl = gpuArray(dlarray(epoch_coords,'CB'));
test_labels_dl = gpuArray(dlarray(epoch_labels,'CB'));

branch1_data = zeros(64,64,2,batchSize);
branch2_data = zeros(num_barch2,batchSize);

for i3 = 1:batchSize
    ran = epoch_indices(i3);
    branch1_data(:,:,:,i3) = A0_all(:,:,:,ran);
    branch2_data(:,i3) = learning_cases(ran,:);
end

epoch_branch1_dl = gpuArray(dlarray(branch1_data,'SSCB'));
epoch_branch2_dl = gpuArray(dlarray(branch2_data,'CB'));

Y_pred = mionet_predict_v2(net_branch1, net_branch2, net_trunk, bias, epoch_branch1_dl, epoch_branch2_dl, test_coords_dl,num_rank0, m);
Y_pred = double(extractdata(Y_pred));

test_labels_dl = double(extractdata(test_labels_dl));
Y_pred = Y_pred*std_labels+mean_labels;
test_labels_dl = test_labels_dl*std_labels+mean_labels;
MSE = mean((Y_pred-test_labels_dl).^2, 'all')
figure
scatter((10.^Y_pred),(10.^test_labels_dl),'filled')
hold on ; plot(0:0.01:200,0:0.01:200 );

%%
function [loss, grads] = modelLoss(net_branch1, net_branch2, net_trunk, ...
    bias, epoch_coords_dl, epoch_labels_dl, epoch_branch1_dl, epoch_branch2_dl,num_rank0,m,delta)

% 前向传播
b1 = predict(net_branch1, epoch_branch1_dl);   % p × batch
b2 = predict(net_branch2, epoch_branch2_dl);   % p × batch
t  = predict(net_trunk,   epoch_coords_dl);    % p × batch

b1 = reshape(b1, num_rank0, m, []);
b2 = reshape(b2, num_rank0, m, []);
t = reshape(t, num_rank0, m, []);
Y_pred = zeros(m, size(b1,3), 'like', b1);   % m × batch
for k = 1:m
    % 取第 k 个通道的所有特征 (num_rank × batch)
    b1_k = squeeze(b1(:, k, :));
    b2_k = squeeze(b2(:, k, :));
    t_k  = squeeze(t(:,  k, :));
    % 点积：逐元素乘后求和
    Y_pred(k, :) = sum(b1_k .* b2_k .* t_k, 1)+bias;
end

loss = mean((Y_pred - epoch_labels_dl).^2, 'all');
% residual = epoch_labels_dl - Y_pred;
% abs_res = abs(residual);
% quadratic = min(abs_res, delta);
% linear = abs_res - quadratic;
% loss = 0.5 * quadratic.^2 + delta * linear;
% loss = mean(loss, 'all');   % 返回标量损失

% 计算梯度
grads.branch1 = dlgradient(loss, net_branch1.Learnables); 
grads.branch2 = dlgradient(loss, net_branch2.Learnables); 
grads.trunk = dlgradient(loss, net_trunk.Learnables); 
grads.bias = dlgradient(loss, bias); 

end


