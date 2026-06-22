
function I_pred_phys = forward_P_dl2(net_branch1, net_branch2, net_trunk, bias, ...
                                    A0_fixed, params_norm, coords, ...
                                    num_rank0, std_labels, mean_labels)
        batch_pts = length(coords);
        X_t = dlarray(coords, 'CB');
        X_b1 = repmat(A0_fixed, 1, 1, 1, batch_pts);
        X_b1 = dlarray(X_b1, 'SSCB');
        X_b2 = repmat(params_norm, 1, batch_pts);
        X_b2 = dlarray(X_b2, 'CB');
        Y_pred_norm = mionet_predict_v2(net_branch1, net_branch2, net_trunk, bias, X_b1, X_b2, X_t, num_rank0, 1);
        % 转置为列向量
        I_log = Y_pred_norm * std_labels + mean_labels;
        I_pred_phys = 10.^I_log;    % 10.^ 对 dlarray 是支持的
end

