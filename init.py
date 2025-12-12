import math
import torch
from torch.nn import functional as F


def initialize(model_ori, dataset, scale=1.0, args=None):
    if args.init_method != 'default':
        for p in model_ori.named_parameters():
            if p[0].endswith('.weight'):
                std_before = p[1].std().item()
                if args.init_method == 'ibp':
                    fan_in, fan_out = torch.nn.init._calculate_fan_in_and_fan_out(p[1])
                    std = math.sqrt(2 * math.pi / (fan_in**2)) * scale
                    torch.nn.init.normal_(p[1], mean=0, std=std)
                    print(f'[IBP init] Reinitialize {p[0]}, std before {std_before:.5f}, std now {p[1].std():.5f}')
                elif args.init_method == 'kaiming':
                    torch.nn.init.kaiming_uniform_(p[1])
                    print(f'[Kaiming init] Reinitialize {p[0]}, std before {std_before:.5f}, std now {p[1].std():.5f}')
                else:
                    raise NotImplementedError

    lower_limit = dataset.lower_limit.to(args.device)
    upper_limit = dataset.upper_limit.to(args.device)
    x = torch.rand(args.batch_size, dataset.x_dim, device=args.device)
    x = x * (upper_limit - lower_limit) + lower_limit

    # Check controller
    if model_ori.output_feedback:
        pass
    else:
        proj_controller = model_ori.controller.net.project_layer
        while True:
            u = model_ori.controller(x)
            x_next, _ = model_ori.dynamics.forward(x / model_ori.scale_input, u)
            x_next = x_next * model_ori.scale_input
            out_of_bound = (F.relu(x_next - upper_limit) + F.relu(lower_limit - x_next)).amax(dim=-1)
            out_of_bound = out_of_bound.mean()
            print('out_of_bound', out_of_bound)
            if out_of_bound > 1:
                proj_controller.weight.data = proj_controller.weight / 2
                proj_controller.bias.data = proj_controller.bias / 2
            else:
                break

    if hasattr(model_ori, "lyapunov"):
        if 'QuadraticLyapunov' in str(type(model_ori.lyapunov)):
            V_psd = model_ori.lyapunov(x)
            current_mean = V_psd.mean()
            print('Initial V_PSD mean:', current_mean.item())
            # Since V is quadratic, V(x) = x^T R^T R x, scaling R by factor alpha
            # results in V_new = alpha^2 * V_old. To achieve target mean of 1:
            # alpha = sqrt(1 / current_mean)
            scaling_factor = (1.0 / current_mean).sqrt()
            model_ori.lyapunov.R.data = model_ori.lyapunov.R * scaling_factor
            V_psd_new = model_ori.lyapunov(x)
            print('Scaled V_PSD mean:', V_psd_new.mean().item())
        elif model_ori.lyapunov.V_psd_form == 'L1':
            assert model_ori.lyapunov.scale == 1

            for _ in range(100):
                V_psd = model_ori.lyapunov._psd(x)
                print('Checking V_PSD', V_psd.max())
                if V_psd.max() > args.lyapunov_psd_init:
                    model_ori.lyapunov.R.data = model_ori.lyapunov.R / 1.25
                else:
                    break

            proj_net = model_ori.lyapunov.net.net[args.lyapunov_depth * 2 - 2]
            while True:
                V_net1 = model_ori.lyapunov._net1(x)
                V = V_psd + V_net1
                print('Checking V', V.mean(), V.max())
                if args.init_shrink and V.max() > 1:
                    proj_net.weight.data = proj_net.weight / 1.25
                    proj_net.bias.data = proj_net.bias / 1.25
                elif V.max() < 0.8:
                    proj_net.weight.data = proj_net.weight * 1.25
                    proj_net.bias.data = proj_net.bias * 1.25
                else:
                    break

        elif model_ori.lyapunov.V_psd_form == 'quadratic':
            for _ in range(100):
                V_psd = model_ori.lyapunov(x)
                print('Checking V_PSD', V_psd.mean())
                if V_psd.mean() > 1:
                    model_ori.lyapunov.R.data = model_ori.lyapunov.R / 2
                else:
                    break

        V = model_ori.lyapunov(x)
        print('Final V', V.mean(), V.max())
