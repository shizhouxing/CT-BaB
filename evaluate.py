import os
from tqdm import tqdm
import torch
from torch.nn import functional as F
from bound_utils import get_bounds
from generate_vnnlib import generate_instances
from roa import eval_roa


def check_not_verified(ub, args):
    lyapunov_x = -ub[:, 0]
    inside = lyapunov_x <= args.rho
    violation = ub[:, 1:]
    not_verified = ((violation > 0).any(dim=-1)) & inside

    max_violation = (inside * F.relu(violation).sum(dim=-1)).max()
    print('max violation', max_violation)

    return not_verified


def evaluate(model_ori, model, loss_func, args, dataset=None):
    eval_rho = args.rho * args.eval_rho_scale
    print(f"Evaluation sublevel-set threshold: {eval_rho} "
          f"(rho={args.rho}, eval_rho_scale={args.eval_rho_scale})")
    model.eval()
    model_ori.eval()
    domains = torch.load(os.path.join(os.path.dirname(args.load), "domains.pt"))
    dm_lb, dm_ub = domains[:2]
    dm_lb_unverified, dm_ub_unverified = [], []

    for k in tqdm(range(0, dm_lb.shape[0], args.batch_size)):
        x_L = dm_lb[k:k+args.batch_size].to(args.device)
        x_U = dm_ub[k:k+args.batch_size].to(args.device)
        ub = get_bounds(model, x_L=x_L, x_U=x_U, bound_method="full-CROWN", args=args)
        # Prefilter at training rho; certified boxes remain valid for a smaller eval_rho.
        not_verified = check_not_verified(ub, args)

        x_L = x_L[not_verified]
        x_U = x_U[not_verified]
        ub = ub[not_verified]

        dm_lb_unverified.append(x_L.cpu())
        dm_ub_unverified.append(x_U.cpu())
    dm_lb_unverified = torch.cat(dm_lb_unverified, dim=0)
    dm_ub_unverified = torch.cat(dm_ub_unverified, dim=0)
    print("Verified:", 1. - dm_lb_unverified.shape[0] / dm_lb.shape[0])
    torch.save((dm_lb_unverified, dm_ub_unverified),
        os.path.join(os.path.dirname(args.load), "domains_unverified.pt"))
    print("Total unverified domains:", dm_lb_unverified.shape[0])

    checkpoint_name = os.path.splitext(os.path.basename(args.load))[0]
    checkpoint_folder = os.path.join(os.path.dirname(args.load), checkpoint_name)

    # Save all unverified domains to a single file
    output_single = os.path.join(checkpoint_folder, "specs_unverified")
    os.makedirs(output_single, exist_ok=True)
    all_lb = dm_lb_unverified / args.scale_input
    all_ub = dm_ub_unverified / args.scale_input
    torch.save((all_lb, all_ub), os.path.join(output_single, "0.pt"))
    print(f"Saved all {dm_lb_unverified.shape[0]} unverified domains to {output_single}/0.pt")
    x_L = loss_func.valid_lower / args.scale_input
    x_U = loss_func.valid_upper / args.scale_input
    generate_instances(
        x_L.unsqueeze(0), x_U.unsqueeze(0),
        x_L, x_U, eval_rho, tolerance=1e-6,
        output_path=os.path.join(output_single, "spec"),
    )

    output_batched = os.path.join(checkpoint_folder, "specs_unverified_batched")
    os.makedirs(output_batched, exist_ok=True)
    num_batches = (dm_lb_unverified.shape[0] + args.unverified_domain_batch_size - 1) // args.unverified_domain_batch_size
    for batch_idx in tqdm(range(num_batches)):
        start_idx = batch_idx * args.unverified_domain_batch_size
        end_idx = min((batch_idx + 1) * args.unverified_domain_batch_size, dm_lb_unverified.shape[0])
        batch_lb = dm_lb_unverified[start_idx:end_idx] / args.scale_input
        batch_ub = dm_ub_unverified[start_idx:end_idx] / args.scale_input
        torch.save((batch_lb, batch_ub), os.path.join(output_batched, f"{batch_idx}.pt"))
    print(f"Saved {num_batches} domain batch files to {output_batched}")

    generate_instances(
        x_L.expand(num_batches, -1),
        x_U.expand(num_batches, -1),
        x_L, x_U, eval_rho, tolerance=1e-6,
        output_path=os.path.join(output_batched, "spec"),
    )

    # Evaluate ROA if eval_roa_ticks is set
    if args.eval_roa_ticks:
        print(f"Evaluating ROA with {args.eval_roa_ticks} ticks...")
        roa_value = eval_roa(
            model_ori.lyapunov,
            dataset.lower_limit, dataset.upper_limit, dataset.hole_lower, dataset.hole_upper,
            rho=eval_rho, scale_input=args.scale_input, num_ticks=args.eval_roa_ticks
        )

        # Save ROA result to roa.txt in checkpoint folder
        roa_file = os.path.join(checkpoint_folder, "roa.txt")
        with open(roa_file, 'w') as f:
            f.write(f"ROA: {roa_value.item()}\n")
        print(f"ROA result saved to {roa_file}")
