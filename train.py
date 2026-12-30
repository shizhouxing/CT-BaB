"""Robust training framework."""

import os
import time

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from auto_LiRPA.utils import MultiAverageMeter

from models import *
from models.loss import LyapunovLoss
from dataset import get_data_loader, prepare_dataset
from attack import PGD
from utils import (load_checkpoint, save_checkpoint, set_seed, get_optimizer, get_lr_scheduler,
                   print_selected_meters, set_file_handler, logger, write_tensorboard, scale_grad_norm)
from arguments import parse_args
from bound_utils import get_bounds
from split import input_split
from plot import plot_V, load_V_baseline
from init import initialize
from evaluate import evaluate


args = parse_args()
args.eval = args.eval or args.plot

if not args.eval:
    if not os.path.exists(args.dir):
        os.makedirs(args.dir)

    writer = SummaryWriter(os.path.join(args.dir, 'log'), flush_secs=10)
    set_file_handler(logger, args.dir)

logger.info('Arguments: %s', args)


def get_rho_loss(model, loss_func, x_L):
    box_radius = (loss_func.valid_upper - loss_func.valid_lower) / 2
    box_center = (loss_func.valid_upper + loss_func.valid_lower) / 2
    x_ref = (torch.rand_like(x_L) * 2 - 1) * args.rho_size * box_radius + box_center
    output_ref = model(x_ref)
    ret_rho = loss_func(loss_term='rho', y=output_ref)
    return ret_rho


def get_observer_loss(model, model_ori, loss_func, x_L, x_U):
    x = torch.rand_like(x_L) * (x_U - x_L) + x_L
    output = model(x)
    x_next_vio = output[:, -x.shape[-1]:]
    x_next = x_next_vio + loss_func.valid_upper
    error = x_next[:, model_ori.dynamics.nx:] / model_ori.scale_input
    loss = (error**2).sum(dim=-1).mean(dim=0)
    return loss


def get_empirical_result(model, loss_func, attacker, x_L, x_U):
    model.eval()
    x_adv = attacker.attack(x_L, x_U)
    output_adv = model(x_adv)
    ret_empirical = loss_func(loss_term='empirical', y=output_adv)
    return ret_empirical


def train_step(model, model_ori, attacker, x_L, x_U, loss_func, meter, opt=None):
    ret_rho = get_rho_loss(model, loss_func, x_L)

    # Verification
    model.train()
    x_M = (x_L + x_U) / 2
    x = BoundedTensor(x_M, PerturbationLpNorm(x_L=x_L, x_U=x_U))

    output_M = model(x)
    ub, uA = get_bounds(model, return_A=True, args=args)

    ret_verified = loss_func(loss_term='verified', y=ub, y_M=output_M)
    ret_verified.update({'ub': ub, 'uA': uA})

    # Adversarial attack
    model.eval()
    batch_size_attack = x_L.shape[0]
    x_adv = attacker.attack(x_L, x_U)

    output_adv = model(x_adv)
    output_adv = output_adv.reshape(batch_size_attack, -1, output_adv.shape[-1])
    ret_empirical = loss_func(loss_term='empirical', y=output_adv)

    included_adv = ret_empirical['inside']
    num_included_adv = included_adv.int().sum()
    included_verified = ret_verified['inside']
    num_included_verified = included_verified.int().sum()

    if included_adv.any():
        loss_empirical = ret_empirical['loss'][included_adv].mean()
    else:
        loss_empirical = 0.
    if included_verified.any():
        loss_verified = (ret_verified['loss'][included_verified]).mean()
    else:
        loss_verified = 0.

    loss = loss_verified * args.loss_verified_weight
    loss = loss + loss_empirical * args.loss_empirical_weight
    loss = loss + ret_rho['loss'] * args.rho_penalty

    if args.sim:
        # Run simulation
        x = x_L + (x_U - x_L) * torch.rand_like(x_L)
        lyap = model_ori.lyapunov(x)
        mask = (lyap <= args.rho).squeeze(-1)
        if not mask.any():
            logger.warning('No simulation')
        else:
            x = x[mask]
            lyap = lyap[mask]
            loss_sim = 0.
            safe_sim = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
            for step in range(args.sim_steps):
                x_next, lyap_next = model_ori(x, sim=True)
                risk_roi = (
                    F.relu(loss_func.valid_lower - x_next).sum(dim=-1, keepdim=True)
                    + F.relu(x_next - loss_func.valid_upper).sum(dim=-1, keepdim=True)
                )
                risk_lyap = F.relu(lyap_next - (1 - args.kappa) * lyap)
                loss_ = (risk_roi + risk_lyap).squeeze(-1) * safe_sim
                safe_ = (
                    (x_next >= loss_func.valid_lower).all(dim=-1, keepdim=True)
                    & (x_next <= loss_func.valid_upper).all(dim=-1, keepdim=True)
                    & (lyap_next <= (1 - args.kappa) * lyap)
                ).squeeze(-1)
                safe_sim = safe_sim & safe_
                loss_sim = loss_sim + loss_
                x = x_next
                lyap = lyap_next
            loss_sim = loss_sim / args.sim_steps
            loss_sim = loss_sim.mean()
            loss = loss + loss_sim * args.loss_sim_weight
            meter.update('sim/loss', loss_sim, x.shape[0])
            meter.update('sim/safe', safe_sim.float().mean(), x.shape[0])

    if model_ori.output_feedback:
        loss_observer = get_observer_loss(model, model_ori, loss_func, x_L, x_U)
        meter.update('main/observer', loss_observer)
        loss = loss + loss_observer * args.loss_observer_weight

    if meter is not None:
        meter.update('main/inside', ret_rho['inside'].float().mean())
        meter.update('main/loss', loss)
        meter.update('adv/loss', loss_empirical)
        meter.update('adv/included', included_adv.float().mean(), included_adv.shape[0])
        meter.update('verified/loss', loss_verified)
        meter.update('verified/included', included_verified.float().mean(), included_verified.shape[0])
        meter.update('main/loss_rho', ret_rho['loss'])
        meter.update('main/unsafe', (~ret_empirical['safe']).sum())
        meter.update('main/ver_safe_in',
                     ret_verified['safe'][included_verified].float().mean(), num_included_verified)

        if num_included_adv > 0:
            for k in ['safe', 'safe_violation']:
                target_k = 'main/adv_safe' if k == 'safe' else f'adv/{k}'
                if isinstance(ret_empirical[k], torch.Tensor) and ret_empirical[k].numel() > 1:
                    meter.update(target_k, ret_empirical[k].float().mean(), ret_empirical[k].shape[0])
                else:
                    meter.update(target_k, ret_empirical[k])
        if num_included_verified > 0:
            for k in ['safe', 'safe_violation', 'max_violation']:
                if k not in ret_verified:
                    continue
                if ret_verified[k] is None:
                    continue
                target_k = 'main/ver_safe' if k == 'safe' else f'verified/{k}'
                if isinstance(ret_verified[k], torch.Tensor) and ret_verified[k].numel() > 1:
                    meter.update(target_k, ret_verified[k].float().mean(), ret_verified[k].shape[0])
                else:
                    meter.update(target_k, ret_verified[k].float())


    loss.backward()
    if args.scale_grad_norm:
        grad_norm = scale_grad_norm(model_ori.parameters(), args.grad_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model_ori.parameters(), max_norm=args.grad_norm)

    opt.step()
    opt.zero_grad()

    if meter is not None:
        meter.update('train/grad_norm', grad_norm, 1)
        meter.update('train/lr', opt.param_groups[0]['lr'], 1)

    return {
        'safe': ret_verified['safe'],
        'inside': included_verified,
        'empirical': ret_empirical,
        'verified': ret_verified,
    }


def main(args):
    set_seed(args.seed)

    dataset = prepare_dataset(args)
    logger.info('Dataset: %s', dataset)

    model_ori = ModelControl(
        valid_lower=dataset.lower_limit,
        valid_upper=dataset.upper_limit,
        controller_width=args.controller_width,
        controller_depth=args.controller_depth,
        controller_act=args.controller_act,
        controller_arch=args.controller_arch,
        lyapunov_func=args.lyapunov_func,
        lyapunov_R_rows=args.lyapunov_R_rows,
        lyapunov_R_scale=args.lyapunov_R_scale,
        lyapunov_width=args.lyapunov_width,
        lyapunov_depth=args.lyapunov_depth,
        lyapunov_psd_form=args.lyapunov_psd_form,
        lyapunov_eps=args.lyapunov_eps,
        lyapunov_scale=args.lyapunov_scale,
        lyapunov_act=args.lyapunov_act,
        lyapunov_x_scale=args.lyapunov_x_scale,
        observer_width=args.observer_width,
        observer_depth=args.observer_depth,
        dynamics=args.dynamics,
        kappa=args.kappa,
        scale_input=args.scale_input,
    ).to(args.device)
    model_ori.eval()
    logger.info('Model: %s', model_ori)

    if args.init:
        initialize(model_ori, dataset, scale=args.init_scale, args=args)

    bound_opts = {
        'compare_crown_with_ibp': args.compare_crown_with_ibp,
        'conv_mode': 'matrix',
        "param": {"auto_requires_grad": False},
        "infer_batch_dim": [],
    }
    model = BoundedModule(
        model_ori, (torch.zeros(2, model_ori.x_dim, device=args.device),),
        bound_opts=bound_opts, device=args.device)
    logger.info('Bounded model: %s', model)

    opt = get_optimizer(model, args)

    if args.load or args.load_last:
        print("Initial dataset size:", len(dataset))
        epoch, step = load_checkpoint(args, args.load, model_ori, dataset, opt=opt)
        print("New dataset size:", len(dataset))
    else:
        epoch = step = 0

    loss_func = LyapunovLoss(valid_lower=dataset.lower_limit,
                             valid_upper=dataset.upper_limit,
                             rho=args.rho,
                             rho_size=args.rho_size,
                             rho_penalty=args.rho_penalty,
                             rho_ratio=args.rho_ratio,
                             hole_size=args.hole_size,
                             kappa=args.kappa,
                             margin=args.margin,
                             device=args.device)

    attacker = PGD(
        model=model_ori, loss_func=loss_func,
        alpha=args.pgd_alpha, restarts=args.pgd_restarts,
        steps=args.pgd_steps,
    )
    lr_scheduler = get_lr_scheduler(opt, args, step)
    meter = MultiAverageMeter()

    if args.plot:
        V_baseline = load_V_baseline(args=args)
        plot_V(model=model_ori, rho=args.rho * args.eval_rho_scale, V_baseline=V_baseline,
               lower_limit=dataset.lower_limit, upper_limit=dataset.upper_limit,
               save_path=args.dir, args=args)
        exit(0)

    if args.eval:
        evaluate(model_ori, model, loss_func, args, dataset)
        exit(0)

    while epoch < args.epochs:
        if step >= args.steps:
            break
        epoch += 1
        train_data = get_data_loader(
            dataset, batch_size=args.batch_size, num_workers=args.num_data_workers)
        logger.info(f'Epoch {epoch}: {len(dataset)} examples, {len(train_data)} batches')
        num_batches = len(train_data)
        start_time = time.time()
        start_step = step
        for i, (x_L, x_U, idx) in enumerate(train_data):
            step += 1
            if step >= args.steps:
                break

            x_L = x_L.to(args.device)
            x_U = x_U.to(args.device)
            idx = idx.to(args.device)

            ret = train_step(
                model=model, model_ori=model_ori, attacker=attacker, x_L=x_L, x_U=x_U,
                loss_func=loss_func, opt=opt, meter=meter)

            unsafe = ~ret['verified']['safe']
            if unsafe.any():
                if (len(dataset) < args.max_num_domains and epoch % args.split_interval == 0
                        and step >= args.split_start_steps and step <= args.split_end_steps):
                    # Limit splitting to avoid exceeding max_num_domains
                    remaining_capacity = args.max_num_domains - len(dataset) - dataset.pending_domains
                    num_to_split = min(unsafe.sum().item(), remaining_capacity)
                    if num_to_split > 0:
                        # Only split the first num_to_split unsafe domains
                        unsafe_indices = unsafe.nonzero(as_tuple=True)[0][:num_to_split]
                        unsafe_mask = torch.zeros_like(unsafe)
                        unsafe_mask[unsafe_indices] = True

                        input_split(
                            dataset, x_L=x_L, x_U=x_U, idx=idx, args=args,
                            unsafe=unsafe_mask, model=model, loss_func=loss_func)
            meter.update('num_domains', len(dataset), step)

            lr_scheduler.step()

            if step % args.log_interval == 0 or i + 1 == num_batches:
                time_per_step = (time.time() - start_time) / (step - start_step)
                logger.info(f'Training step {step} ({time_per_step:.2f}s/step): '
                            f'{print_selected_meters(meter)}')
                if step % args.log_interval == 0:
                    write_tensorboard(writer, meter, step)
                    meter.reset()

            if (step + 1 == args.split_start_steps
                    or step % args.save_interval == 0 or step == args.split_end_steps
                    or step == args.steps):
                save_checkpoint(
                    model_ori, model, opt, dataset, epoch, step, args.dir, args.hf,
                    save_domains=args.save_domains)

        else:
            dataset.commit_split()


if __name__ == '__main__':
    main(args)
