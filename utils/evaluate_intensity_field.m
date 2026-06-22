function [nmae_val, ssim_val, nmse_val] = evaluate_intensity_field(I_pred, I_gt)
% EVALUATE_INTENSITY_FIELD 计算光强场的nMAE和全局SSIM (修复版)
%   输入: I_pred - 预测光强矩阵 (H×W)
%         I_gt   - PSM真值光强矩阵 (H×W)
%   输出: nmae_val - 归一化平均绝对误差 (%)
%         ssim_val - 全局结构相似性指数 (标量, 0~1)

    % === 1. nMAE 计算 (全局能量归一化) ===
    abs_diff = sum((I_pred(:) - I_gt(:)).^2);
    gt_energy = sum((I_gt(:)).^2);
    
    if gt_energy < eps
        warning('Ground truth energy is near zero.');
        nmse_val = NaN;
    else
        nmse_val = (abs_diff / gt_energy) * 100; 
    end

    abs_diff2 = sum(abs(I_pred(:) - I_gt(:)));
    gt_energy2 = sum(abs(I_gt(:)));
    
    if gt_energy2 < eps
        warning('Ground truth energy is near zero.');
        nmae_val = NaN;
    else
        nmae_val = (abs_diff2 / gt_energy2) * 100; 
    end
    
    % === 2. 全局 SSIM 计算 (修复协方差维度问题) ===
    % 展平为一维向量
    x = I_pred(:);
    y = I_gt(:);
    
    % 动态范围 L 取真值场最大值
    L = max(y); 
    K1 = 0.01; K2 = 0.03;
    C1 = (K1 * L)^2;
    C2 = (K2 * L)^2; 
    mu_x = mean(x);
    mu_y = mean(y);
    
    % 【核心修复】使用总体方差/协方差公式直接计算标量，避免cov()返回矩阵
    N = length(x);
    var_x = sum((x - mu_x).^2) / N;
    var_y = sum((y - mu_y).^2) / N;
    cov_xy = sum((x - mu_x) .* (y - mu_y)) / N; 
    
    numerator = (2*mu_x*mu_y + C1) * (2*cov_xy + C2);
    denominator = (mu_x^2 + mu_y^2 + C1) * (var_x + var_y + C2);
    
    ssim_val = numerator / denominator;
end