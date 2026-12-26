function I_pred_phys = forward_P_dl2(net_branch1, net_branch2, net_trunk, bias, ...
                                    A0_fixed, params_norm, coords, ...
                                    num_rank0, std_labels, mean_labels)
% One-shot differentiable forward: branch networks are evaluated once and the trunk
% network is evaluated for all query points in a single batch.
    b1 = predict(net_branch1, dlarray(A0_fixed, 'SSCB'));
    b2 = forward(net_branch2, dlarray(params_norm, 'CB'));
    t  = predict(net_trunk,   dlarray(coords, 'CB'));
    b1 = reshape(b1, num_rank0, 1, []);
    b2 = reshape(b2, num_rank0, 1, []);
    t  = reshape(t,  num_rank0, 1, []);
    Y = sum(b1.*b2.*t, 1) + bias;
    Y = reshape(Y, 1, []);
    I_log = Y * std_labels + mean_labels;
    I_pred_phys = 10.^I_log;
end
