"""Utilities."""
import random
import os
import logging
import math
import torch
import numpy as np
from auto_LiRPA.utils import logger
from models import *  # pylint: disable=wildcard-import,unused-wildcard-import


def set_file_handler(logger, logdir):
    file_handler = logging.FileHandler(os.path.join(logdir, 'train.log'))
    file_handler.setFormatter(
        logging.Formatter('%(levelname)-8s %(asctime)-12s    %(message)s'))
    logger.addHandler(file_handler)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_checkpoint(args, load_path, model, dataset=None, loss_func=None, opt=None):
    if args.load_last:
        last_step = -1
        for filename in os.listdir(args.dir):
            if filename.endswith('.pt'):
                last_step = max(last_step, int(filename.split('.')[0]))
        if last_step != -1:
            load_path = os.path.join(args.dir, f'{last_step}.pt')
    checkpoint = torch.load(load_path)
    logger.info('Checkpoint loaded from %s', load_path)

    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)
    if opt is not None:
        opt.load_state_dict(checkpoint['optimizer'])

    if args.load_domains:
        dataset.load_checkpoint(args.load_domains)
    else:
        logger.warning('Domains not loaded')

    return checkpoint.get('epoch', 0), checkpoint['step']


def save_checkpoint(model, model_bound, opt, dataset, epoch, step, dir, hf, save_domains=True):
    sync_params(model, model_bound)
    save_path = os.path.join(dir, f'{step}.pt')
    torch.save({
        'state_dict': model.state_dict(),
        'optimizer': opt.state_dict(),
        'step': step,
        'epoch': epoch,
    }, save_path)
    logger.info('Checkpoint saved to %s', save_path)

    if hf:
        try:
            model.save_pretrained(dir)
            model.push_to_hub(hf, private=True)
        except:
            pass

    if save_domains:
        path_domains = os.path.join(dir, 'domains.pt')
        dataset.save(path_domains)
        logger.info('Domains saved to %s', path_domains)


def get_optimizer(model, args):
    logger.info('Model parameters:')
    for param in model.named_parameters():
        logger.info('%s: shape: %s', param[0], param[1].shape)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.opt == 'Adam':
        opt = torch.optim.Adam(params, lr=args.lr)
    elif args.opt == 'SGD':
        opt = torch.optim.SGD(params, lr=args.lr)
    else:
        raise NotImplementedError
    logger.info('Optimizer: %s', opt)
    return opt


def write_tensorboard(writer, meter, step):
    if writer is None:
        return
    for k in meter.sum_meter.keys():
        writer.add_scalar(k, meter.avg(k), step)


def print_selected_meters(meter):
    ret = ''
    ret += f'loss={meter.avg("main/loss"):.4f}'
    ret += f', unsafe={meter.avg("main/unsafe"):.2f}'
    ret += f', ver={meter.avg("main/ver_safe_in"):.4f}'
    ret += f', inside={meter.avg("main/inside"):.6f}'
    return ret


def sync_params(model_ori, model, reverse=False):
    """Sync parameters between model_ori and bounded model.

    Args:
        model_ori: Original model
        model: Bounded model
        reverse: If False (default), sync from model to model_ori.
                 If True, sync from model_ori to model.
    """
    state_dict_loss = model.state_dict()
    state_dict = model_ori.state_dict()

    for name in state_dict_loss:
        if name.endswith('.param'):
            name_ori = model[name[:-6]].ori_name
        elif name.endswith('.buffer'):
            name_ori = model[name[:-7]].ori_name
        else:
            raise ValueError(f"Unexpected parameter name: {name}")
        assert name_ori in state_dict

        if reverse:
            # Sync from model_ori to model
            state_dict_loss[name] = state_dict[name_ori]
        else:
            # Sync from model to model_ori
            state_dict[name_ori] = state_dict_loss[name]

    if reverse:
        model.load_state_dict(state_dict_loss)
    else:
        model_ori.load_state_dict(state_dict)


def get_lr_scheduler(opt, args, step=0):
    if args.lr_scheduler == 'multistep':
        lr_milestones = []
        for i in range(args.steps // args.lr_decay_interval):
            lr_milestones.append((i + 1) * args.lr_decay_interval)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=lr_milestones, gamma=args.lr_decay)
    elif args.lr_scheduler == 'cosine':
        num_cycles = 0.5
        factor_func = lambda s: (
            (float(s) / float(max(1, args.lr_warmup_steps)))
            if s < args.lr_warmup_steps
            else max(0.0, 0.5 * (1.0 + math.cos(
                math.pi * float(num_cycles) * 2.0
                * float(s - args.lr_warmup_steps)
                / float(max(1, args.steps - args.lr_warmup_steps)))))
        )
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor_func)
    else:
        raise NotImplementedError(f"Unknown lr_scheduler: {args.lr_scheduler}")

    for i in range(step):
        lr_scheduler.step()
    logger.info('Learning rate: %s', [p['lr'] for p in opt.param_groups])

    return lr_scheduler


@torch.no_grad()
def scale_grad_norm(parameters, norm_goal, norm_type=2.0) -> torch.Tensor:
    # Modified from https://pytorch.org/docs/stable/_modules/torch/nn/utils/clip_grad.html#clip_grad_norm_
    # The major difference is that we not only clip the gradient norm
    # but also scale it when it is smaller than the threshold
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    norm_goal = float(norm_goal)
    norm_type = float(norm_type)
    if len(grads) == 0:
        return torch.tensor(0.0)
    norms = [torch.linalg.vector_norm(g, norm_type) for g in grads]
    total_norm = torch.linalg.vector_norm(
        torch.stack([norm for norm in norms]), norm_type
    )
    scale = norm_goal / (total_norm + 1e-6)
    for g in grads:
        g.mul_(scale)
    return total_norm
