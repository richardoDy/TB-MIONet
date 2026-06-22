function Y_pred = mionet_predict_v2(net_branch1, net_branch2, net_trunk, bias, X_b1, X_b2, X_t,num_rank0, m)
    % 拆分合并策略的前向传播（与 modelLoss 中一致，但不计算梯度）
    % 输入均为 dlarray，格式 'CB'
    b1 = predict(net_branch1, X_b1);   % (p*m) × batch
    b2 = predict(net_branch2, X_b2);
    t  = predict(net_trunk,   X_t);

    b1 = reshape(b1, num_rank0, m, []);
    b2 = reshape(b2, num_rank0, m, []);
    t  = reshape(t,  num_rank0, m, []);
    
    Y_pred = zeros(m, size(b1,3), 'like', b1);
    for k = 1:m
        b1k = squeeze(b1(:, k, :));
        b2k = squeeze(b2(:, k, :));
        tk  = squeeze(t(:,  k, :));
        Y_pred(k, :) = sum(b1k .* b2k .* tk, 1);
    end
    Y_pred = Y_pred + bias;   % bias 为 m×1
end




