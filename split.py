import torch
from torch.nn import functional as F
from bound_utils import get_verified_result
from utils import logger


def bf_split(x_L, x_U, ratio=0.5, flat=False, three_branch=False):
    input_dim = x_L.shape[-1]
    num_branches = 3 if three_branch else 2
    new_x_L = x_L.expand(num_branches, input_dim, -1, -1).clone()
    new_x_U = x_U.expand(num_branches, input_dim, -1, -1).clone()
    if three_branch:
        x_M1 = x_L * (1 - ratio) + x_U * ratio
        x_M2 = x_L * ratio + x_U * (1 - ratio)
        for i in range(input_dim):
            new_x_U[0, i, :, i] = x_M1[:, i]
            new_x_L[1, i, :, i] = x_M1[:, i]
            new_x_U[1, i, :, i] = x_M2[:, i]
            new_x_L[2, i, :, i] = x_M2[:, i]
    else:
        x_M = x_L * (1 - ratio) + x_U * ratio
        for i in range(input_dim):
            new_x_U[0, i, :, i] = x_M[:, i]
            new_x_L[1, i, :, i] = x_M[:, i]
    if flat:
        new_x_L = new_x_L.view(-1, input_dim)
        new_x_U = new_x_U.view(-1, input_dim)
    return new_x_L, new_x_U


def split_with_decision(x_L, x_U, decision):
    if decision.ndim == 1:
        decision = decision.unsqueeze(-1)

    x_M = (x_L + x_U) / 2
    x_M = torch.gather(x_M, dim=-1, index=decision)

    x_U_left = x_U.clone()
    x_L_right = x_L.clone()
    x_U_left.scatter_(dim=-1, index=decision, src=x_M)
    x_L_right.scatter_(dim=-1, index=decision, src=x_M)
    return x_L_right, x_U_left


def get_branching_decision(x_L, x_U, model, loss_func, args, return_all_results=False):
    # Use naive split if there are too many domains
    if x_L.shape[0] > args.split_max_bf_domains:
        return get_branching_decision_naive(x_L, x_U)

    input_dim = x_L.shape[-1]
    new_x_L = x_L.expand(2, input_dim, -1, -1).clone()
    new_x_U = x_U.expand(2, input_dim, -1, -1).clone()
    x_M = (x_L + x_U) / 2
    for i in range(input_dim):
        new_x_U[0, i, :, i] = x_M[:, i]
        new_x_L[1, i, :, i] = x_M[:, i]
    new_x_L = new_x_L.view(-1, new_x_L.shape[-1])
    new_x_U = new_x_U.view(-1, new_x_U.shape[-1])

    loss = []
    # Calculate violation_sum if needed for scoring or return_all_results
    use_violation = args.split_loss == 'violation' or return_all_results
    violation_sum = [] if use_violation else None
    if args.split_batch_size is None:
        args.split_batch_size = args.batch_size
    for i in range((new_x_L.shape[0] + args.split_batch_size - 1) // args.split_batch_size):
        new_x_L_ = new_x_L[i*args.split_batch_size:(i+1)*args.split_batch_size]
        new_x_U_ = new_x_U[i*args.split_batch_size:(i+1)*args.split_batch_size]
        ret_branched = get_verified_result(
            x_L=new_x_L_, x_U=new_x_U_, model=model,
            loss_func=loss_func, args=args
        )
        loss.append(ret_branched['loss'])
        if use_violation:
            # Calculate violation sum for violation-based scoring
            ub = ret_branched['ub']
            lyapunov_x = -ub[:, 0]
            violation = ub[:, 1:]
            inside = lyapunov_x <= loss_func.rho
            viol_sum = inside * F.relu(violation).sum(dim=-1)
            violation_sum.append(viol_sum)

    loss = torch.concat(loss, dim=0).reshape(2, input_dim, -1)

    if use_violation:
        violation_sum_tensor = torch.concat(violation_sum, dim=0).reshape(2, input_dim, -1)
        score = violation_sum_tensor.sum(dim=0)
    else:
        score = loss.sum(dim=0)

    decision = score.argmin(dim=0)

    if return_all_results:
        # Return actual violations for adaptive splitting tracking
        if args.split_loss == 'violation':
            return decision, violation_sum_tensor
        else:
            # Compute violations even when split_loss != 'violation'
            return decision, violation_sum_tensor
    return decision


def get_branching_decision_naive(x_L, x_U, hint=True):
    if hint:
        return (x_U - x_L + 10000 * ((x_L < 0) & (x_U > 0))).argmax(dim=-1)
    else:
        return (x_U - x_L).argmax(dim=-1)


@torch.no_grad()
def input_split(dataset, x_L, x_U, idx, args,
                unsafe=None, model=None, loss_func=None, decision=None):
    if unsafe is not None:
        x_L, x_U, idx = x_L[unsafe], x_U[unsafe], idx[unsafe]

    if decision is None:
        decision = get_branching_decision(
            x_L, x_U, model=model, loss_func=loss_func, args=args)

    x_L_right, x_U_left = split_with_decision(x_L, x_U, decision)
    dataset.add_split(idx.cpu(), x_L_right.cpu(), x_U_left.cpu())
