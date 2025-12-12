import math
import torch
from utils import logger
from tensor_storage import TensorStorage


class InputDomainDataset(torch.utils.data.Dataset):
    def __init__(self,
                 lower_limit, upper_limit,  # region where we need to verify
                 hole_lower=None, hole_upper=None,    # region where we exclude from the verification
                 hole_size=0, max_init_size=1.0, scale_input=1.0):
        self.lower_limit = torch.tensor(lower_limit) * scale_input
        self.upper_limit = torch.tensor(upper_limit) * scale_input
        self.box_size = self.upper_limit - self.lower_limit
        self.hole_size = hole_size
        if hole_lower is not None:
            self.hole_lower = torch.tensor(hole_lower)
            self.hole_upper = torch.tensor(hole_upper)
        else:
            self.hole_lower = self.lower_limit * hole_size
            self.hole_upper = self.upper_limit * hole_size

        self.x_dim = self.lower_limit.shape[0]
        if isinstance(max_init_size, (int, float)):
            max_init_size = [max_init_size]
        if len(max_init_size) == 1:
            self.max_init_size = [max_init_size[0] * scale_input] * self.x_dim
        else:
            self.max_init_size = [s * scale_input for s in max_init_size]

        self.dm_lb = TensorStorage((1, self.x_dim))
        self.dm_ub = TensorStorage((1, self.x_dim))
        self.splits = []
        self.pops = []
        self.pending_domains = 0

        self.seed_x_L, self.seed_x_U = [], []
        self._construct_initial_domains()
        self.seed_x_L = torch.concat(self.seed_x_L).view(-1, self.x_dim)
        self.seed_x_U = torch.concat(self.seed_x_U).view(-1, self.x_dim)

        # Store the actual initial domains after splitting
        self.initial_x_L = self.dm_lb._storage[:self.dm_lb.num_used].clone()
        self.initial_x_U = self.dm_ub._storage[:self.dm_ub.num_used].clone()

    def __repr__(self):
        return (
            'InputDomainDataset(\n'
            f'  lower_limit={self.lower_limit},\n'
            f'  upper_limit={self.upper_limit},\n'
            f'  hole_lower={self.hole_lower},\n'
            f'  hole_upper={self.hole_upper}\n'
            f'  length={self.__len__()}'
            ')'
        )

    def _construct_initial_domains(self):
        self._construct_subboxes(self.lower_limit, self.upper_limit, self.hole_lower, self.hole_upper)

    def _construct_subboxes(self, lower_limit, upper_limit, hole_lower, hole_upper,
                            use_max_init_size=True):
        if (hole_lower == 0).all() and (hole_upper == 0).all():
            self._construct_init_splits(lower_limit, upper_limit,
                                        use_max_init_size=use_max_init_size)
            return

        lower_cur = lower_limit.clone()
        upper_cur = upper_limit.clone()

        for i in range(self.x_dim):
            lower = lower_cur.clone()
            upper = upper_cur.clone()
            lower[i] = hole_upper[i]
            self._construct_init_splits(lower, upper, use_max_init_size=use_max_init_size)

            lower = lower_cur.clone()
            upper = upper_cur.clone()
            upper[i] = hole_lower[i]
            self._construct_init_splits(lower, upper, use_max_init_size=use_max_init_size)

            lower_cur[i] = hole_lower[i]
            upper_cur[i] = hole_upper[i]

    def _construct_init_splits(self, lower, upper, verbose=True, use_max_init_size=True):
        self.seed_x_L.append(lower)
        self.seed_x_U.append(upper)
        meshgrid = []
        box_size = []
        for i in range(self.x_dim):
            size_full = upper[i] - lower[i]
            if use_max_init_size:
                num_splits = math.ceil(size_full / self.max_init_size[i] - 1e-6)
            else:
                num_splits = 1
            if lower[i] < 0 and upper[i] > 0:
                if num_splits % 2:
                    num_splits += 1
            if verbose:
                logger.info(f'Input dimension {i}: '
                            f'size={size_full:.5f}, '
                            f'lower={lower[i]:.5f}, '
                            f'upper={upper[i]:.5f}, '
                            f'num_splits={num_splits}')
            ratios = torch.arange(0, num_splits, 1)
            meshgrid.append(ratios)
            box_size.append(size_full / num_splits)
        box_size = torch.tensor(box_size)
        meshgrid = torch.meshgrid(*meshgrid)
        lb = torch.concat(
            [torch.tensor(item.reshape(-1)) for item in meshgrid]
        ).reshape(self.x_dim, -1).t() * box_size + lower
        ub = lb + box_size
        if verbose:
            logger.info(f'Adding {lb.shape[0]} examples to the initial dataset.')

        self.append(lb, ub)

    def append(self, lb, ub):
        self.dm_lb.append(lb)
        self.dm_ub.append(ub)

    def __getitem__(self, index):
        return (self.dm_lb._storage[index],
                self.dm_ub._storage[index],
                index)

    def __len__(self):
        return self.dm_lb.num_used

    def add_split(self, idx, x_L_right, x_U_left):
        self.splits.append((idx, x_L_right, x_U_left))
        self.pending_domains += x_L_right.shape[0]

    def commit_split(self):
        for idx, x_L_right, x_U_left in self.splits:
            x_U = self.dm_ub._storage[idx]
            self.append(x_L_right, x_U)
            self.dm_ub._storage[idx] = x_U_left
        self.splits = []
        self.pending_domains = 0

    def add_pop(self, idx):
        self.pops.extend(idx.tolist() if isinstance(idx, torch.Tensor) else [idx])

    def commit_pop(self):
        if len(self.pops) == 0:
            return
        # Create a mask of indices to keep
        pops_set = set(self.pops)
        keep_indices = [i for i in range(self.dm_lb.num_used) if i not in pops_set]
        keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        num_kept = len(keep_indices)
        old_num_used = self.dm_lb.num_used

        # Get the data we want to keep
        lb_kept = self.dm_lb._storage[keep_indices]
        ub_kept = self.dm_ub._storage[keep_indices]

        if num_kept < old_num_used:
            # Pop extra elements
            extra = old_num_used - num_kept
            self.dm_lb.pop(extra)
            self.dm_ub.pop(extra)

        # Replace storage with kept data
        self.dm_lb._storage[:num_kept] = lb_kept
        self.dm_ub._storage[:num_kept] = ub_kept

        if num_kept > old_num_used:
            # Append additional items
            self.dm_lb.append(lb_kept[old_num_used:])
            self.dm_ub.append(ub_kept[old_num_used:])

        self.pops = []

    def commit(self):
        """Commit both splits and pops in order."""
        self.commit_split()
        self.commit_pop()

    def save(self, path):
        domains = (
            self.dm_lb._storage[:self.dm_lb.num_used],
            self.dm_ub._storage[:self.dm_ub.num_used],
        )
        torch.save(domains, path)

    def clear(self):
        self.dm_lb.pop(self.dm_lb.num_used)
        self.dm_ub.pop(self.dm_ub.num_used)
        self.splits = []
        self.pending_domains = 0

    def load_checkpoint(self, path):
        self.clear()
        data = torch.load(path)
        if len(data) == 3:
            # Old format with dm_weight
            dm_lb, dm_ub, dm_weight = data
        else:
            # New format without dm_weight
            dm_lb, dm_ub = data
        self.dm_lb.append(dm_lb)
        self.dm_ub.append(dm_ub)
        logger.info(f'{dm_lb.shape[0]} domains loaded from {path}')

    def update_data(self, idx, lb, ub):
        self.dm_lb._storage[idx.cpu()] = lb.cpu()
        self.dm_ub._storage[idx.cpu()] = ub.cpu()


def get_data_loader(dataset, batch_size, shuffle=True, num_workers=8):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
        pin_memory=True, num_workers=num_workers)


class InputDomainDatasetEval(torch.utils.data.Dataset):
    """Read-only dataset for evaluation. Much faster loading from checkpoint."""
    def __init__(self, lower_limit, upper_limit, hole_lower=None, hole_upper=None, hole_size=0, scale_input=1.0):
        self.lower_limit = torch.tensor(lower_limit) * scale_input
        self.upper_limit = torch.tensor(upper_limit) * scale_input
        self.x_dim = self.lower_limit.shape[0]
        self.dm_lb = None
        self.dm_ub = None

        # Add hole information for ROA evaluation
        if hole_lower is not None:
            self.hole_lower = torch.tensor(hole_lower) * scale_input
            self.hole_upper = torch.tensor(hole_upper) * scale_input
        else:
            self.hole_lower = self.lower_limit * hole_size
            self.hole_upper = self.upper_limit * hole_size

    def __getitem__(self, index):
        return (self.dm_lb[index],
                self.dm_ub[index],
                index)

    def __len__(self):
        return len(self.dm_lb) if self.dm_lb is not None else 0

    def load_checkpoint(self, path):
        data = torch.load(path)
        if len(data) == 3:
            # Old format with dm_weight
            dm_lb, dm_ub, dm_weight = data
        else:
            # New format without dm_weight
            dm_lb, dm_ub = data
        # Directly assign tensors (much faster than TensorStorage)
        self.dm_lb = dm_lb
        self.dm_ub = dm_ub
        logger.info(f'{dm_lb.shape[0]} domains loaded from {path}')

    def save(self, path):
        domains = (self.dm_lb, self.dm_ub)
        torch.save(domains, path)

    def clear(self):
        self.dm_lb = None
        self.dm_ub = None


def prepare_dataset(args):
    if args.lower_limit is None:
        args.lower_limit = [-item for item in args.upper_limit]

    if args.eval:
        # Use lightweight eval dataset for faster loading
        dataset = InputDomainDatasetEval(
            lower_limit=args.lower_limit, upper_limit=args.upper_limit,
            hole_lower=getattr(args, 'hole_lower', None), hole_upper=getattr(args, 'hole_upper', None),
            hole_size=getattr(args, 'hole_size', 0), scale_input=args.scale_input,
        )
    else:
        dataset = InputDomainDataset(
            lower_limit=args.lower_limit, upper_limit=args.upper_limit,
            hole_size=args.hole_size, max_init_size=args.max_init_size, scale_input=args.scale_input,
        )
    return dataset
