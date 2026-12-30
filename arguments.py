# pylint: disable=line-too-long

"""Arguments."""

import argparse
import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to YAML config file')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dir', type=str, default='experiment')
    parser.add_argument('--hf', type=str)
    parser.add_argument('--load', type=str)
    parser.add_argument('--load_last', action='store_true')
    parser.add_argument('--load_domains', type=str)
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--save_interval', type=int, default=1000)
    parser.add_argument('--no_save_domains', action='store_false', dest='save_domains')

    # Data
    parser.add_argument('--hole_size', type=float, default=1e-3)
    parser.add_argument('--lower_limit', type=float, nargs='+')
    parser.add_argument('--upper_limit', type=float, nargs='+')
    parser.add_argument('--max_init_size', type=float, default=[1.0], nargs='+')
    parser.add_argument('--num_data_workers', type=int, default=8)
    parser.add_argument('--scale_input', type=float, default=1.0)

    # Modeling
    parser.add_argument('--lyapunov_func', type=str, default='quadratic')
    parser.add_argument('--lyapunov_width', type=int, default=[64], nargs='+')
    parser.add_argument('--lyapunov_depth', type=int, default=2)
    parser.add_argument('--lyapunov_eps', type=float, default=1e-8)
    parser.add_argument('--lyapunov_act', type=str, default='relu')
    parser.add_argument('--lyapunov_R_rows', type=int, default=6)
    parser.add_argument('--lyapunov_R_scale', type=float, default=1.0)
    parser.add_argument('--lyapunov_scale', type=float, default=1.0)
    parser.add_argument('--lyapunov_psd_form', type=str, default="quadratic")
    parser.add_argument('--lyapunov_psd_init', type=float, default=1e-4)
    parser.add_argument('--lyapunov_x_scale', type=float, default=1.0, help='Scale factor for x in quadratic Lyapunov function')
    parser.add_argument('--controller_width', type=int, default=8)
    parser.add_argument('--controller_depth', type=int, default=2)
    parser.add_argument('--controller_act', type=str, default='relu')
    parser.add_argument('--controller_arch', type=str, default='ff')
    parser.add_argument('--observer_width', type=int, default=8)
    parser.add_argument('--observer_depth', type=int, default=2)
    parser.add_argument('--dynamics', type=str, default="pendulum")
    parser.add_argument('--rho', type=float, default=1.0)
    parser.add_argument('--kappa', type=float, default=0)
    parser.add_argument('--init_method', type=str, default='default')
    parser.add_argument('--no_init', action='store_false', dest='init')
    parser.add_argument('--init_scale', type=float, default=1.0)

    # Optimizer
    parser.add_argument('--opt', type=str, default='Adam')
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--lr_decay_interval', type=int, default=1000)
    parser.add_argument('--lr_decay', type=float, default=0.95)
    parser.add_argument('--lr_scheduler', type=str, default='multistep')
    parser.add_argument('--lr_warmup_steps', type=int, default=0)
    parser.add_argument('--grad_norm', type=float, default=10.0)
    parser.add_argument('--no_scale_grad_norm', dest='scale_grad_norm', action='store_false')

    # Training
    parser.add_argument('--batch_size', type=int, default=30000)
    parser.add_argument('--loss_observer_weight', type=float, default=0.0)
    parser.add_argument('--rho_size', type=float, default=1.0)
    parser.add_argument('--rho_ratio', type=float, default=0.5, help='No need to apply rho loss when the inside ratio is above a threshold.')
    parser.add_argument('--rho_penalty', type=float, default=0.1)
    parser.add_argument('--loss_empirical_weight', type=float, default=1e4)
    parser.add_argument('--loss_verified_weight', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=int(1e8))
    parser.add_argument('--steps', type=int, default=200000)
    parser.add_argument('--margin', type=float, default=1e-2)

    # Spliting
    parser.add_argument('--split_interval', type=int, default=1)
    parser.add_argument('--split_start_steps', type=int, default=100)
    parser.add_argument('--split_end_steps', type=int, default=5000)
    parser.add_argument('--max_num_domains', type=int, default=100000000)
    parser.add_argument('--split_batch_size', type=int, default=200000)
    parser.add_argument('--split_max_bf_domains', type=int, default=200000,
                        help='Use naive split if there are too many domains.')

    # Bounding
    parser.add_argument('--bound_method', type=str, default='CROWN',
                        choices=['IBP', 'CROWN-IBP', 'CROWN', 'full-CROWN', 'forward', 'forward+backward'])
    parser.add_argument('--no_compare_crown_with_ibp', dest='compare_crown_with_ibp',
                        action='store_false')
    parser.add_argument('--no_crown_for_x_next', action='store_false',
                        dest='crown_for_x_next')

    # Simulation
    parser.add_argument('--no_sim', dest='sim', action='store_false')
    parser.add_argument('--sim_steps', type=int, default=10)
    parser.add_argument('--loss_sim_weight', type=float, default=1e6)

    # Attack
    parser.add_argument('--pgd_alpha', type=float, default=0.25)
    parser.add_argument('--pgd_steps', type=int, default=10)
    parser.add_argument('--pgd_restarts', type=int, default=1)

    # Evaluation
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--eval_rho_scale', type=float, default=0.9,
                        help='Test-time sublevel-set threshold as a fraction of rho, '
                             'used for verification specs, ROA estimation, and plots (0 < scale <= 1).')
    parser.add_argument('--eval_roa_ticks', type=int)
    parser.add_argument('--unverified_domain_batch_size', type=int, default=100000,
                        help='Number of unverified domains per batch file')

    # First parse to get config file if specified
    args, remaining = parser.parse_known_args()

    # Load config file if specified
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)

        # Set defaults from config file
        if config:
            parser.set_defaults(**config)

    # Parse again with config defaults applied
    args = parser.parse_args()
    if not 0 < args.eval_rho_scale <= 1:
        parser.error('--eval_rho_scale must satisfy 0 < scale <= 1')

    return args
