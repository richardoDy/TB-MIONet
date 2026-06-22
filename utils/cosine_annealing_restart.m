function lr = cosine_annealing_restart(epoch, T0, initial_lr, min_lr)
    % epoch: 当前训练轮次（从0开始）
    % T0:   重启周期长度
    cycle = floor(epoch / T0);
    epoch_in_cycle = epoch - cycle * T0;
    cos_inner = pi * epoch_in_cycle / T0;
    lr = min_lr + (initial_lr - min_lr) * (1 + cos(cos_inner)) / 2;
end