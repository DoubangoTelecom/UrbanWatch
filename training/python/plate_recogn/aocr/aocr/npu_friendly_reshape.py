
import torch, torch.nn as nn

# einops.Rearrange not npu friendly: complex reshapes
# friendly reshape = transpose + squeeze / unsqueeze

class npu_friendly_transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int):
        super(npu_friendly_transpose, self).__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x:torch.Tensor):
        return x.transpose(self.dim0, self.dim1)

class npu_friendly_squeeze(nn.Module):
    def __init__(self, dim :int):
        super(npu_friendly_squeeze, self).__init__()
        self.dim = dim

    def forward(self, x:torch.Tensor):
        return x.squeeze(self.dim)

class npu_friendly_permute_unsqueeze(nn.Module):
    def __init__(self, per_dims, unsq_dim):
        super(npu_friendly_permute_unsqueeze, self).__init__()
        self.per_dims = per_dims
        self.unsq_dim = unsq_dim

    def forward(self, x:torch.Tensor):
        return x.permute(self.per_dims).unsqueeze(self.unsq_dim)

class npu_friendly_permute_squeeze(nn.Module):
    def __init__(self, per_dims, sq_dim):
        super(npu_friendly_permute_squeeze, self).__init__()
        self.per_dims = per_dims
        self.sq_dim = sq_dim

    def forward(self, x:torch.Tensor):
        return x.permute(self.per_dims).squeeze(self.sq_dim)


