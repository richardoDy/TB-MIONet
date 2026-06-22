clear; clc; close all;
parallel.gpu.enableCUDAForwardCompatibility(true);
addpath('models');
addpath('utils');
% ====================== 1. 加载训练好的网络和归一化参数 ======================
load('TB_MIONet_weights');   % 包含: net_branch1, net_trunk, bias, num_rank0, m
%       mean_cases, std_cases, mean_labels, std_labels
%       mean_coords, std_coords

% ====================== 2. 固定物理参数 ======================
w0      = 0.07;          % 束腰半径 [m]
v       = 4;            % 风速 1.1123e+06[m/s]
z0      = 6000;         % 传输距离 [m]
alpha   = 3e-5;       % 吸收系数 [m^-1]
lambda  = 1.064e-6;     % 波长 [m]

% 从固定参数计算无量纲量（不依赖于功率的部分）
N_F     = 2* pi * w0^2 / (lambda * z0);   % 菲涅耳数
beta    = alpha * z0;                  % 吸收参数
% 其他固定大气常数（用于计算 N_D）
n0      = 1.000313;
Gamma   = 1.4;
rho0    = 1.3025;
cp      = 1006;
cs      = 340;
dn_dT   = -1e-6;    % 折射率温度系数 [K^-1]

% ====================== 3. 生成固定的初始光场 (峰值振幅归一化) ======================
% 无量纲网格（固定范围 -5 到 5，64×64）
p.NN = 64;
LL = 8;
p.dx = LL/p.NN;

xi = (-p.NN/2 : p.NN/2 - 1) * p.dx;
eta = xi;
[XI, ETA] = meshgrid(xi, eta);
p.xi = XI; p.eta = ETA;

% 频率网格 (用于角谱法传递函数)
mN2 = -p.NN/2 : p.NN/2 - 1;
nN2 = -p.NN/2 : p.NN/2 - 1;
p.dom = @(m) m + p.NN/2;
p.dom2 = @(m) m - p.NN/2;
m1 = [p.dom(1:p.NN/2) p.dom2(p.NN/2+1:1:p.NN)];
n1 = [p.dom(1:p.NN/2) p.dom2(p.NN/2+1:1:p.NN)];
p.m2 = mN2' * ones(1, length(nN2));
p.n2 = ones(length(mN2), 1) * nN2;
p.ii = 1:p.NN;
p.jj = 1:p.NN;
p.ii2 = p.ii' * ones(1, length(p.jj));
p.jj2 = ones(length(p.ii), 1) * p.jj;
% ====================== 初始光场 (峰值振幅=1) ======================
% 高斯振幅分布 (无量纲坐标)
p.B0 = exp(-((p.xi.^2 + p.eta.^2) / 2));
% 透镜相位 (频率域实现，与原始代码一致)
xxs = @(zff) exp(1i * 2*pi/lambda * (p.m2.^2 + p.n2.^2) * (w0 * p.dx)^2 / (2 * zff));
p.B10 = p.B0 .* xxs(z0);
% 固定初始光场，训练时 A0 未额外归一化，直接使用
A0_fixed = cat(3, real(p.B10), imag(p.B10));
% ====================== 4. 构造时空坐标（靶面，固定时间点，如稳态） ======================
% 这里选择无量纲时间 τ = 1.2（热晕已经充分发展但尚未完全饱和）
tau_target = 1.5;

NN_line = 200;                     % 在 y 方向采样的点数
L_out = 8;                         % 横向范围（无量纲）
dx_out = L_out / NN_line;

eta_line = zeros(NN_line,1);                       % x = 0
xi_line = linspace(-L_out/2, L_out/2, NN_line)';

% 归一化坐标（使用训练时保存的统计量）
x_norm = (xi_line - mean_coords(1)) / std_coords(1);
y_norm = (eta_line - mean_coords(2)) / std_coords(2);
t_norm = (tau_target - mean_coords(3)) / std_coords(3);

% 构建坐标矩阵，每行一个样本 (x, y, t)
coords = [x_norm, y_norm, repmat(t_norm, NN_line, 1)]';

% ====================== 6. 优化循环 ======================
% 待优化变量：功率 P（单位 W）
P_init = 0.5;                % 初始功率 0.5 kW
P_kW = dlarray(P_init, 'CB');    % 可训练变量
% 优化超参数
num_rank0 = 300;
max_iters = 100;
lr = 0.01;                     % 学习率（根据梯度尺度调整）
avgGrad = []; avgSqGrad = [];
P_history = zeros(max_iters,1);
peak_history = zeros(max_iters,1);

I_aim = 4e5;  % 靶面峰值强度预期

fprintf('Start power optimization (aim: achieve a specific peak beam intensity on target plane)）\n');
tic
for iter = 1:max_iters
    [loss, grad,I_peak,I_pred_phys] = dlfeval(@compute_loss, P_kW, net_branch1, net_branch2, net_trunk, bias, ...
        A0_fixed, coords, num_rank0, std_labels, mean_labels, ...
        lambda, w0, z0, beta, alpha, n0, rho0, cp, v, ...
        mean_cases, std_cases,I_aim);

    [P_kW, avgGrad, avgSqGrad] = adamupdate(P_kW, grad, avgGrad, avgSqGrad, iter, lr);
    IIx(:,iter) = extractdata(I_pred_phys);
    % 8. 记录历史
    P_curr = extractdata(P_kW);
    peak_curr = extractdata(I_peak);
    P_history(iter) = P_curr;
    peak_history(iter) = peak_curr;
    % 9. 显示进度
    if mod(iter, 1) == 0 || iter == 1
        fprintf('Iter %3d: P = %.3f kW, peak intensity = %.3e W/m²\n', ...
            iter, P_curr, peak_curr);
        figure(1);
        subplot(2,1,1);
        plot(1:iter, P_history(1:iter), 'b-o', 'LineWidth', 1.5);
        xlabel('迭代次数'); ylabel('功率 (kW)');
        title('功率优化过程');
        grid on;
        subplot(2,1,2);
        plot(1:iter, peak_history(1:iter), 'r-s', 'LineWidth', 1.5);
        xlabel('迭代次数'); ylabel('靶面峰值光强 (W/m²)');
        title('峰值光强变化');
        grid on;
        drawnow;
    end

    % 10. 早停（当功率变化很小时）
    if iter > 3
        rel_change1 = abs(peak_history(iter)-I_aim);
        rel_change2 = abs(peak_history(iter-1)-I_aim);
        rel_change3 = abs(peak_history(iter-2)-I_aim);
        Ihistory(iter) = rel_change1/I_aim;
        if rel_change1 < 0.01*I_aim && rel_change2 < 0.01*I_aim  && rel_change3 < 0.01*I_aim% 相对变化小于 1%，认为收敛
            fprintf('相对变化收敛于迭代 %d\n', iter);
            break;
        end
    end

end

toc


optimal_P = P_history(iter);
% ====================== 7. 结果可视化 ======================
fprintf('\nOptimal initial power: %.2f kW\n', optimal_P);

% ====================== 5. 定义功率优化相关函数 ======================
% 5.1 根据功率 P 计算参数分支的输入（无量纲参数并归一化）

function [loss,grads,I_peak,I_pred_phys] = compute_loss(P_kW, net_branch1, net_branch2, net_trunk, bias, ...
    A0_fixed, coords, num_rank0, std_labels, mean_labels, ...
    lambda, w0, z0, beta, alpha, n0, rho0, cp, v, ...
    mean_cases, std_cases,I_aim)

% 注意：get_params_norm 内部使用 extractdata(P) 获取数值，这是允许的，
% 因为这里的输入已经是数值，不参与微分。但是 P 本身是 dlarray，不可直接用于普通运算。
% 更好的做法是让 get_params_norm 也处理 dlarray，但这里简化：先提取数值。
% 由于 P 是标量，extractdata 不会破坏梯度（因为后续计算不依赖于它内部的计算图？）
% 实际上这里提前提取数值会使梯度无法从 params_norm 回传到 P，因为 params_norm 的构造依赖于 P 的数值。
% 因此必须重新设计 get_params_norm 使其支持 dlarray，或者将 N_D 的计算公式直接写在这里，使用 dlarray 运算。
% 最简单的方法：将 get_params_norm 中的运算全部改为支持 dlarray，例如使用 dlarray 版本的乘除幂。
% 为简化，我们假设用户愿意重写该函数，这里给出基于 dlarray 的 N_D 计算。
% 下面给出内联实现：

P = P_kW*1000;
NF = 2*pi/lambda*w0^2/z0;
N_omega = 0;
n_T = -1e-6; % 折射率温度系数
if beta < 0.01
    f_factor = 1;
else
    f_factor = (2/beta^2) * (beta - 1 + exp(-beta));
end
% 聚焦修正因子 q(F)
xf = NF;
q_factor = (2*xf^2/(xf-1)) * (1 - log(xf)/(xf-1));
% 扫描修正因子 s(N_omega)
if N_omega == 0
    s_factor = 1;
else
    s_factor = (2/N_omega^2) * ((N_omega+1)*log(N_omega+1) - N_omega);
end
N0 = (-n_T * alpha * P* z0^2) / (pi * n0 * rho0 * cp * v * w0^3);
I0 = P / (pi * w0^2);
% 计算总畸变参数N (公式23)
N_D = N0 * f_factor * q_factor * s_factor;
params_phys = [N_D; beta; NF];
params_norm = (params_phys - mean_cases') ./ std_cases';
% 前向传播（保持 dlarray）
% 使用修正后的 forward_P 函数（内部不调用 extractdata）

I_pred_phys = forward_P_dl2(net_branch1, net_branch2, net_trunk, bias, ...
    A0_fixed, params_norm, coords, num_rank0, std_labels, mean_labels);

I_pred_phys = I_pred_phys.*I0;

% [~, idx] = max(I_pred_phys);  % 先找到最大点位置
% 
% % 取左右各 1 个点进行积分（共3个点），防止索引越界
% idx_left = max(1, idx-1);
% idx_right = min(length(I_pred_phys), idx+1);
% F = sum(I_pred_phys(idx_left:idx_right));  % 这就是你的新目标函数值

I_peak = max(I_pred_phys);          % 标量 dlarray

loss = abs(I_peak-I_aim);                     % 负峰值光强

grads = dlgradient(loss, P_kW);
end