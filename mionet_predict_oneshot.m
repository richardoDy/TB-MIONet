function Y = mionet_predict_oneshot(net_branch1, net_branch2, net_trunk, bias, A0_img, param_norm, Coords, num_rank0, m)
%MIONET_PREDICT_ONESHOT One-shot TB-MIONet inference for a full spatial field.
%   Because every query point of one target-plane field shares the same
%   branch inputs (initial field A0_img and parameters param_norm), the two
%   branch networks are evaluated only once, and the trunk network is
%   evaluated for all query points in a single batch. This removes the
%   per-batch branch recomputation and is substantially faster than the
%   batched mionet_predict_v2.
%
%   Inputs:
%     net_branch1 : branch network for the initial field (SSCB input)
%     net_branch2 : branch network for the parameters (CB input)
%     net_trunk   : trunk network for the coordinates (CB input)
%     bias        : trainable bias, m x 1
%     A0_img      : dlarray of size [H, W, 2], format 'SSCB'
%     param_norm  : dlarray of size [num_params, 1], format 'CB'
%     Coords      : dlarray of size [num_coords, N], format 'CB'
%     num_rank0   : rank of the tensor-product trunk features
%     m           : number of output channels
%
%   Output:
%     Y           : dlarray of size [m, N]

if ~isdlarray(A0_img)
    A0_img = dlarray(A0_img, 'SSCB');
end
if ~isdlarray(param_norm)
    param_norm = dlarray(param_norm, 'CB');
end
if ~isdlarray(Coords)
    Coords = dlarray(Coords, 'CB');
end

b1 = predict(net_branch1, A0_img);      % [p*m, 1]
b2 = predict(net_branch2, param_norm);  % [p*m, 1]
t  = predict(net_trunk,   Coords);      % [p*m, N]

b1 = reshape(b1, num_rank0, m, []);
b2 = reshape(b2, num_rank0, m, []);
t  = reshape(t,  num_rank0, m, []);

N = size(t, 3);
Y = zeros(m, N, 'like', t);
for k = 1:m
    Y(k, :) = sum(squeeze(b1(:, k, :)) .* squeeze(b2(:, k, :)) .* squeeze(t(:, k, :)), 1);
end
Y = Y + bias;   % bias is m x 1
end
