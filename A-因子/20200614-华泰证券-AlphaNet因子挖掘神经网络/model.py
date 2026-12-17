import torch
from torch import nn


class TSOperators:
    @staticmethod
    def _get_rolling_window(x, d, stride):
        return x.unfold(-1, d, stride)

    @staticmethod
    def ts_sum(x, d, stride=10):
        return TSOperators._get_rolling_window(x, d, stride).sum(-1)

    @staticmethod
    def ts_mean(x, d, stride=10):
        return TSOperators._get_rolling_window(x, d, stride).mean(-1)

    @staticmethod
    def ts_stddev(x, d, stride=10):
        return TSOperators._get_rolling_window(x, d, stride).std(unbiased=False, dim=-1)

    @staticmethod
    def ts_max(x, d, stride=10):
        return TSOperators._get_rolling_window(x, d, stride).max(-1)[0]

    @staticmethod
    def ts_min(x, d, stride=10):
        return TSOperators._get_rolling_window(x, d, stride).min(-1)[0]

    @staticmethod
    def ts_return(x, d, stride=10):
        windows = TSOperators._get_rolling_window(x, d, stride)
        first = windows[..., 0]
        last  = windows[..., -1]
        return (last - first) / (first + 1e-6)

    @staticmethod
    def ts_decaylinear(x, d, stride=10):
        weights = torch.arange(1, d + 1, device=x.device, dtype=x.dtype)
        weights = weights / weights.sum()
        window = TSOperators._get_rolling_window(x, d, stride)
        return (window * weights).sum(-1)

    @staticmethod
    def ts_zscore(x, d, stride=10):
        window = TSOperators._get_rolling_window(x, d, stride)
        mean = window.mean(dim=-1)
        std  = window.std(unbiased=False, dim=-1) + 1e-6
        return mean / std

    @staticmethod
    def ts_cov(x, d, stride=10):
        v = TSOperators._get_rolling_window(x, d, stride)
        v = v - v.mean(dim=-1, keepdim=True)
        B, C, T_out, D = v.shape

        v = v.permute(0, 2, 1, 3)
        v_flat = v.reshape(B * T_out, C, D)

        cov_mat = torch.bmm(v_flat, v_flat.transpose(1, 2)) / D

        row_idx, col_idx = torch.triu_indices(C, C, offset=1, device=x.device)
        pairwise = cov_mat[:, row_idx, col_idx]

        pairwise = pairwise.reshape(B, T_out, -1).permute(0, 2, 1)
        return pairwise

    @staticmethod
    def ts_corr(x, d, stride=10):
        v = TSOperators._get_rolling_window(x, d, stride)
        v = v - v.mean(dim=-1, keepdim=True)
        B, C, T_out, D = v.shape

        v = v.permute(0, 2, 1, 3)
        v_flat = v.reshape(B * T_out, C, D)

        conv = torch.bmm(v_flat, v_flat.transpose(1, 2)) / D
        std_flat = torch.sqrt((v_flat ** 2).sum(dim=-1) / D + 1e-8)
        std_mat = std_flat.unsqueeze(2) * std_flat.unsqueeze(1)
        corr_mat = conv / std_mat

        row_idx, col_idx = torch.triu_indices(C, C, offset=1, device=x.device)
        pairwise = corr_mat[:, row_idx, col_idx]

        pairwise = pairwise.reshape(B, T_out, -1).permute(0, 2, 1)
        return pairwise


class AlphaLayer(nn.Module):
    def __init__(self, op_name, d, num_channels, stride=10):
        super().__init__()
        self.op_name = op_name
        self.d = d
        self.stride = stride
        self.bn = nn.BatchNorm1d(num_channels)

    def forward(self, x):
        op_func = getattr(TSOperators, self.op_name)
        x = op_func(x, self.d, self.stride)
        x = self.bn(x)
        return x


class PoolLayer(nn.Module):
    def __init__(self, pool_type, d, num_channels, stride=3):
        super().__init__()
        self.pool_type = pool_type
        self.d = d
        self.stride = stride
        self.bn = nn.BatchNorm1d(num_channels)

    def forward(self, x):
        if self.pool_type == 'mean':
            x = nn.functional.avg_pool1d(x, self.d, stride=self.stride)
        elif self.pool_type == 'max':
            x = nn.functional.max_pool1d(x, self.d, stride=self.stride)
        elif self.pool_type == 'min':
            x = -nn.functional.max_pool1d(-x, self.d, stride=self.stride)
        x = self.bn(x)
        return x


class AlphaNet(nn.Module):
    def __init__(self, input_channels=8, op_d=10, hidden_dim=30,
                 window_size=30, op_stride=10, pool_d=3, pool_stride=3):
        super().__init__()
        pair_channels = input_channels * (input_channels - 1) // 2

        self.uni_ops = nn.ModuleDict({
            'ts_stddev': AlphaLayer('ts_stddev', op_d, input_channels, op_stride),
            'ts_zscore': AlphaLayer('ts_zscore', op_d, input_channels, op_stride),
            'ts_return': AlphaLayer('ts_return', op_d, input_channels, op_stride),
            'ts_decaylinear': AlphaLayer('ts_decaylinear', op_d, input_channels, op_stride),
            'ts_mean': AlphaLayer('ts_mean', op_d, input_channels, op_stride),
        })

        self.bi_ops = nn.ModuleDict({
            'ts_corr': AlphaLayer('ts_corr', op_d, pair_channels, op_stride),
            'ts_cov': AlphaLayer('ts_cov', op_d, pair_channels, op_stride),
        })

        self.pools_uni = nn.ModuleDict({
            name: nn.ModuleList([
                PoolLayer('mean', pool_d, input_channels, pool_stride),
                PoolLayer('max', pool_d, input_channels, pool_stride),
                PoolLayer('min', pool_d, input_channels, pool_stride),
            ]) for name in self.uni_ops.keys()
        })

        self.pools_bi = nn.ModuleDict({
            name: nn.ModuleList([
                PoolLayer('mean', pool_d, pair_channels, pool_stride),
                PoolLayer('max', pool_d, pair_channels, pool_stride),
                PoolLayer('min', pool_d, pair_channels, pool_stride),
            ]) for name in self.bi_ops.keys()
        })

        T_extract = (window_size - op_d) // op_stride + 1
        T_pool = (T_extract - pool_d) // pool_stride + 1
        uni_extract_dim = T_extract * input_channels
        bi_extract_dim = T_extract * pair_channels
        uni_pool_dim = T_pool * input_channels
        bi_pool_dim = T_pool * pair_channels
        total_dim = (5 * (uni_extract_dim + 3 * uni_pool_dim) +
                     2 * (bi_extract_dim + 3 * bi_pool_dim))

        self.flatter = nn.Flatten(start_dim=-2, end_dim=-1)
        self.mlp = nn.Sequential(
            nn.Linear(in_features=total_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features=hidden_dim, out_features=1),
        )

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                if layer == self.mlp[0]:
                    nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                else:
                    nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='linear')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        feat_list = []
        for name, op in self.uni_ops.items():
            out = op(x)
            feat_list.append(self.flatter(out))
            for pool in self.pools_uni[name]:
                feat_list.append(self.flatter(pool(out)))
        for name, op in self.bi_ops.items():
            out = op(x)
            feat_list.append(self.flatter(out))
            for pool in self.pools_bi[name]:
                feat_list.append(self.flatter(pool(out)))
        combined = torch.cat(feat_list, dim=-1)
        return self.mlp(combined)
