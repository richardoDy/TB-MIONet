
clear; clc;
parallel.gpu.enableCUDAForwardCompatibility(true);
addpath('models');
addpath('utils');
load('TB_MIONet_weights');   % 包含 net_branch1, net_branch2, net_trunk, bias 等

% load('par_data.mat');       % 包含 mean_labels, std_labels, mean_N, std_N, mean_beta, std_beta 等
tic
% 预测参数
clear m

mm1.p0 = 1;  % 1为GS光束，2为PD光束，3为空心光束
mm1.p1 = 3;
mm1.p2 = 8;
mm1.p3 = 4;
mm1.p4 = 5;
mm1.p5 = 5;

if mm1.p0 == 2
    mm1.NPD = 2*randi([1,4],1);
end

P0 = mm1.p1*1e3;          % 激光功率 [W]
w0 = mm1.p2*1e-2;         % 束腰半径 (强度1/e半径) [m]
L = 8;                 % 横向范围倍数 (无量纲，实际半宽 = L * w0)
NN = 256;               % 网格点数 (偶数)
v = mm1.p3;               % 横向风速 [m/s] (沿x方向)
Lambda = 1.064e-6;      % 波长 [m]
alpha_abs = mm1.p5*1e-5;     % 吸收系数 [m^-1]
z0 = mm1.p4*1e3;          % 传输距离 (靶面距离) [m]
f = z0;                 % 透镜焦距 (聚焦在靶面) [m]
time_factor = 1.5;      % 仿真总时间 = time_factor * (w0/v) [s]
nout = 100;             % 相位屏数量
% 大气常数
n0 = 1.000313; gamma = 1.4; rho0 = 1.3025; cp = 1006; cs = 340;

%% ====================== 参数结构体 (与原始代码一致) ======================
p = struct(); 
p.W = P0;               % 功率 [W]
p.a = w0;               % 束腰半径 [m]
p.L = L;                % 横向范围倍数
p.NN = NN;              % 网格点数
p.cp = cp; p.cs = cs; p.Gamma = gamma; p.n0 = n0; p.p0 = rho0; 

% 时间步长 (原始代码固定值)
p.dt = 0.0002;          % [s] 
p.time = time_factor * (p.a / v); 

p.nt = round(p.time / p.dt); 
p.ep1 = 1; p.ep2 = 1; 
p.z0 = z0;                  % 传输距离 [m]
p.zf = f;                   % 透镜焦距 [m]
p.nout = nout;
p.dz5 = p.z0 / p.nout;      % 每屏厚度 [m]
p.Lambda = Lambda;          % 波长 [m]
p.Alpha0 = alpha_abs;       % 消光系数 [m^-1]
p.Alpha1 = alpha_abs;       % 吸收系数 [m^-1]
p.k = 2*pi / p.Lambda;      % 波数 [rad/m]

% 流体力学参数
p.cs = p.cs / p.n0;
p.c = (p.Gamma - 1) / p.cs^2;
p.Nf = @(dz) (p.k * p.a^2 / dz);          % 菲涅尔数
p.d_Tau = p.dt * p.cs / p.a;              % 无量纲时间步长
p.d_Tau2 = p.d_Tau;
p.Nd = p.k * p.dz5 * (p.n0 - 1) * ((p.Alpha1 * (p.Gamma - 1) * p.a * p.W) / (p.p0 * p.cs^3 * pi * p.a^2));
p.v = v;

% 计算无量纲参数 N 和 beta
I0 = p.W / (pi * p.a^2);        % 峰值光强 [W/m^2]
zR = pi * p.a^2 / Lambda;           % 瑞利长度 [m]
N = 2 * p.k^2 * p.a^3 * (p.n0-1) * (p.Gamma-1) * p.Alpha1 * I0 / (p.p0 * p.v * p.cs^2); 
beta = p.Alpha1 * z0; 
fprintf('N = %.4f, beta = %.4f\n', N, beta); 

% if N > 6000
% L = 14;                 % 横向范围倍数 (无量纲，实际半宽 = L * w0)
% end

% 网格步长 (无量纲)
p.dx = p.L / p.NN;      % 无量纲网格间距
p.m0 = fix(v * p.dt / (p.dx * p.a));      % 风移动的格子数
p.f0 = p.m0 + 1 - (v * p.dt) / (p.dx * p.a); 

% 无量纲网格坐标 (范围 -L/2 到 L/2)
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

%% ====================== 初始光场 (峰值振幅=1) ======================
% 高斯振幅分布 (无量纲坐标)
if mm1.p0 == 1
p.B0 = exp(-((p.xi.^2 + p.eta.^2) / 2));
elseif mm1.p0 == 2
    p.B0 = exp(-((p.xi.^2 + p.eta.^2) / 2).^mm1.NPD); 
    IP0 = sum(sum(abs(p.B0).^2))*(p.dx*p.a)^2; 
    p.B0 = sqrt(p.W/I0/IP0) * p.B0;
elseif mm1.p0 == 3
    p.B0 = -exp(-((p.xi).^2 + (p.eta).^2)/ 0.1)+exp(-(p.xi.^2 + p.eta.^2)/ 1);
    IP0 = sum(sum(abs(p.B0).^2))*(p.dx*p.a)^2; 
    p.B0 = sqrt(p.W/I0/IP0) * p.B0;
end

% 透镜相位 (频率域实现，与原始代码一致)
xxs = @(zff) exp(1i * p.k * (p.m2.^2 + p.n2.^2) * (p.a * p.dx)^2 / (2 * zff));
p.B10 = p.B0 .* xxs(p.zf);
A0_lens = p.B10;

%% ====================== 传播初始化 ======================
% 自由空间传递函数 (半步长) - 使用重新索引后的频率网格
xs0 = @(ll, pNf) exp(1i * (2*pi/p.L).^2 * (p.m2(m1,n1).^2 + p.n2(m1,n1).^2) / (2 * pNf));
B12 = zeros(p.NN, p.NN);
for ll = 1:1  % 单波长
    fa1 = fft2(p.B10) ./ p.NN;
    fa1 = fa1 .* xs0(ll, p.Nf(p.dz5));
    B12 = ifft2(fa1) .* p.NN;
end

for kkk = 1:1
% 密度场和光强历史
p5 = zeros(p.NN, p.NN, p.nout);
IIb5 = zeros(p.NN, p.NN, p.nout);
% 全步长传递函数
xs = @(ll) exp(1i * (2*pi/(p.L)).^2 * (p.m2(m1,n1).^2 + p.n2(m1,n1).^2) / (2 * p.Nf(p.dz5/2)));
%% ====================== 主时间循环 ======================
tic

for mm = 0:p.nt
    t_phys = mm * p.dt;                     % 物理时间 [s]
    t_norm = t_phys / (p.a / p.v);          % 无量纲时间 τ = t / (w0/v)
    fprintf('时间步 %d/%d, τ = %.3f\n', mm+1, p.nt+1, t_norm);
    
    B1 = B12;   % 每个时间步重置为半层前的场
    
    for ki = 1:p.nout
        
        % 1. 热晕相位屏
        pf = -real(p5(:,:,ki)) * p.Nd;
        A1 = B1 .* exp(1i * pf);
        
        % 2. 自由传播一个全步长 dz5 (通过两次半步长)
        fa1 = fft2(A1) ./ p.NN;
        fa1 = fa1 .* xs();
        A1 = ifft2(fa1) .* p.NN;            % 当前屏中心处的场 (z = ki*dz5)
        B1 = ifft2(fa1 .* xs()) .* p.NN;    % 下一个半层起点场 (z = (ki+0.5)*dz5)
        
        % 3. 计算光强 (考虑吸收)
        I = exp(-p.Alpha1 * ki * p.dz5) * abs(A1).^2;
        IIb5(:,:,ki) = I;
        
        % 4. 密度场更新 (一阶迎风差分，与原始代码一致)
        if1 = (p.jj2 - p.m0) > 1;
        if2 = (p.jj2 - p.m0) > 0;
        jc1 = p.jj - p.m0 - 1;
        jc1(jc1 < 1) = 1;
        jc2 = p.jj - p.m0;
        jc2(jc2 < 1) = 1;
        term1 = (1 - p.f0) * p5(p.ii, p.jj, ki);
        term2 = p.f0 * p5(p.ii, p.jj, ki);
        term3 = (1 - p.f0) * I(p.ii, p.jj) * p.d_Tau2 / 2;
        term4 = p.f0 * I(p.ii, p.jj) * p.d_Tau2 / 2;
        term5 = (2*I(p.ii, p.jj) - IIb5(p.ii, p.jj, ki)) * p.d_Tau2 / 2;
        p5(:,:,ki) = (term1(p.ii, jc1) .* if1) + (term2(p.ii, jc2) .* if2) ...
                     - (term3(p.ii, jc1) .* if1) - (term4(p.ii, jc2) .* if2) - term5;

    end
    Ireal(:,:,mm+1) = I;
    % 可视化 (可选，每20个时间步显示一次)
    % if mod(mm,20) == 0 || mm == p.nt
    %     figure(1)
    %     imagesc(I); axis image; colormap('jet'); colorbar;
    %     title(sprintf('τ = %.2f, ζ = 1.0', t_norm));
    %     drawnow;
    % end
end
t1(kkk) = toc;
kkk
end
%%
% 计算无量纲参数 N, beta（根据物理参数）
NF = p.k*p.a^2/p.z0;
a0 = p.a;
N_omega = 0;
n_T = -1e-6; % 折射率温度系数
N_A_abs = alpha_abs * p.z0;
if N_A_abs < 0.01
    f_factor = 1;
else
    f_factor = (2/N_A_abs^2) * (N_A_abs - 1 + exp(-N_A_abs));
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
N0 = (-n_T * alpha_abs * p.W * p.z0^2) / (pi * p.n0 * p.p0 * p.cp * p.v * a0^3);  
    % 计算总畸变参数N (公式23)
N_fG = N0 * f_factor * q_factor * s_factor; 

%%
beta = p.Alpha1 * z0;
% 将初始光场拆分为实部和虚部（便于保存）
A0_real1 = real(A0_lens);
A0_imag1 = imag(A0_lens);
xx_norm = (XI - mean_coords(1))/std_coords(1);
yy_norm = (ETA - mean_coords(2))/std_coords(2);

% 固定 z 和 t（假设靶面距离归一化后为 z=1，时间 t=1.5 等）
z = 1;   % 物理归一化后靶面 z=1
A0_real = A0_real1(1:4:end, 1:4:end);   % 64×64
A0_imag = A0_imag1(1:4:end, 1:4:end);
A0_img = cat(3, A0_real, A0_imag);           % 64×64×2

param_norm = [N_fG, beta, NF];
param_norm = (param_norm - mean_cases)./std_cases;

batch_size_pred = 4096;
for k1 = 1:151
    tic
    tau = (k1-1)*0.01;                               % 物理归一化后的时间
    % z_norm = (z - mean_coords(3)) / std_coords(3);
    t_norm = (tau - mean_coords(3)) / std_coords(3);
    % 构建坐标矩阵（每行一个样本）
    Coords = [xx_norm(:), yy_norm(:), repmat(t_norm, p.NN^2, 1)];
    % 分支网络固定输入（A0 图像和参数）
    % 参数归一化      
    % 预测批次大小（根据 GPU 显存调整，例如 256、512）
    num_points = size(Coords, 1);
    num_batches = ceil(num_points / batch_size_pred);
    % 预分配输出数组
    %
    I_pred_all = zeros(num_points, 1);
    for batch = 1:num_batches
        idx_start = (batch-1)*batch_size_pred + 1;
        idx_end = min(batch*batch_size_pred, num_points);
        batch_pts = idx_end - idx_start + 1;
        % 当前批次的坐标
        coords_batch = Coords(idx_start:idx_end, :)';   % 4 × batch_pts
        X_t = gpuArray(dlarray(coords_batch, 'CB'));
        % 分支输入：A0 图像复制到批次维度
        X_b1 = repmat(A0_img, 1, 1, 1, batch_pts);      % 64×64×2×batch_pts
        X_b1 = gpuArray(dlarray(X_b1, 'SSCB'));
        % 分支输入2：参数复制
        X_b2 = repmat(param_norm', 1, batch_pts);       % 2 × batch_pts
        X_b2 = gpuArray(dlarray(X_b2, 'CB'));
        % 预测（假设你的预测函数名为 mionet_predict_v2）
        % 注意：该函数应返回 m×batch 的 dlarray，这里 m=1
        num_rank0 = 300;
        Y_pred_norm = mionet_predict_v2(net_branch1, net_branch2, net_trunk, bias, ...
            X_b1, X_b2, X_t, num_rank0, 1);
        Y_pred_norm = extractdata(Y_pred_norm)';        % batch_pts × 1
        I_pred_all(idx_start:idx_end) = Y_pred_norm;
    end
    % 反归一化得到光强   
    I_pred_phys = (I_pred_all * std_labels + mean_labels)';
    I_pred_phys = 10.^(I_pred_phys);
    I_img = reshape(I_pred_phys, [p.NN, p.NN]);
    t2(k1) = toc;
    I_img = I_img*(sum(sum(abs(A0_lens).^2))*exp(-alpha_abs*p.z0)/sum(sum(I_img))); 
    % 可视化
    % figure(2)
    % imagesc(xi, eta, I_img);
    % axis image; colorbar;
    % title('预测靶面光强分布');
    % xlabel('x (m)'); ylabel('y (m)');
    % drawnow;
    moviedata(:,:,k1) = I_img;
end

%%
mmax = max(max(max(I)),max(max(I_img)));
figure
subplot(1,3,1)
imagesc(I)
set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((151-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)
text(0.5, 0.93, 'PSM', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');

clim([0, mmax]);
% colormap(brewermap([], 'BrBG'));  % 调用前面设置的配色方案
colorbar;
subplot(1,3,2)
imagesc(I_img)

set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((151-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)
text(0.5, 0.93, 'PSM', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');
clim([0, mmax]);
% colormap(brewermap([], 'BrBG'));  % 调用前面设置的配色方案
colorbar;
subplot(1,3,3)
imagesc(abs(I-I_img))

set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((151-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)
text(0.5, 0.93, 'PSM', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');
clim([0, mmax]);
% colormap(brewermap([], 'BrBG'));  % 调用前面设置的配色方案
colorbar;

%%
% 定义视频属性 
fps = 6;
myVideo = VideoWriter('myVideo.mp4');
myVideo.FrameRate = fps;
myVideo.Quality = 100;
open(myVideo);

fig = figure;
set(fig,'Position',[500, 400, 1600, 600]);

for i1 = 1:151

m1 = max(max(moviedata(:,:,i1)));
m2 = max(max(Ireal(:,:,i1)));
mmax = max(m1,m2);

tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
% 绘制第一个子图
nexttile;
imagesc(xi, eta, Ireal(:,:,i1));
% mesh(XI,ETA,Ireal(:,:,i1));
% view(45,55)
set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm/\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((i1-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)
text(0.5, 0.93, 'PSM', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');
clim([0, mmax]);
axis([-3 3 -3 3]);
% colormap(brewermap([], 'PuOr'));
% colormap(jet)

% 第二个子图
nexttile;
imagesc(xi, eta, moviedata(:,:,i1)); 
% mesh(XI,ETA,moviedata(:,:,i1));
% view(45,55)
set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm /\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm /\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((i1-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)

text(0.5, 0.93, 'TB-MIONet', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');
clim([0, mmax]);
axis([-3 3 -3 3]);
% colormap(brewermap([], 'BrBG'));
% colormap(jet)

% 第三个子图
nexttile;
imagesc(xi, eta, abs(Ireal(:,:,i1)-moviedata(:,:,i1))); 
% mesh(XI,ETA, abs(Ireal(:,:,i1)-moviedata(:,:,i1)));
% view(45,55)
set(gca, 'FontSize',30,'FontWeight','bold','fontname','Times New Roman','LineWidth',2.5);
xlabel('\itx\rm /\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);      
ylabel('\ity\rm /\itw_{\rm0}','FontWeight','bold','fontname','Times New Roman','Color','k','FontSize',30);  
% titleString = strcat('\itt\rm=', num2str((i1-1)*0.01), ' \itw_{\rm0}/\itv_{\rms}');
titleString = strcat('\itt\rm=', num2str((i1-1)*0.0002), ' s');
title(titleString,'fontname','Times New Roman','Color','k','FontSize',30)
text(0.5, 0.93, 'residual', ...
    'Units','normalized', ...
    'HorizontalAlignment','center', ...
    'FontSize',30, ...
    'FontWeight','bold', ...
    'FontName','Times New Roman', ...
    'Color','w');
clim([0, mmax]);
axis([-3 3 -3 3]);
% colormap(brewermap([], 'BrBG'));
% colormap(jet)

colorbar;
ylabel(colorbar, '\itI\rm (a.u.)');

% 添加共用的 colorbar，放在整个布局的右侧
% cb = colorbar;
% cb.Layout.Tile = 'east';   % 关键：将 colorbar 放置在布局外侧，不影响子图大小
drawnow;  
frame = getframe(gcf); % 获取当前图形窗口的帧 
writeVideo(myVideo, frame); % 将帧写入视频文件 
end
% 关闭文件 
close(myVideo);

[nmae_val, ssim_val, nmse_val] = evaluate_intensity_field(I, I_img)