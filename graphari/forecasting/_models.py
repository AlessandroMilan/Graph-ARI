"""Neural network architectures for municipal count forecasting.

Municipality-level forwards return exponentiated node counts.
Administrative pooling is shared in the public Forecaster, after exponentiation.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, SAGEConv

class MultimodalGraphWaveNetForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, num_nodes, horizon, agg_matrix, static_hidden=16, residual_channels=64, dilation_channels=64, num_dilation_layers=5, dilation_base=2, adaptive_emb_dim=16, dropout=0.1, mix_alpha=0.5, add_self_loops=True):
        super().__init__()
        if num_nodes <= 0:
            raise ValueError('num_nodes must be positive.')
        if horizon <= 0:
            raise ValueError('horizon must be positive.')
        if num_dilation_layers <= 0:
            raise ValueError('num_dilation_layers must be positive.')
        self.num_nodes = int(num_nodes)
        self.horizon = int(horizon)
        self.residual_channels = int(residual_channels)
        self.add_self_loops = bool(add_self_loops)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('static_adj_cache', None, persistent=False)
        self.register_buffer('agg_matrix', agg_matrix)
        self.num_states = agg_matrix.size(0)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        in_channels = dynamic_dim + static_hidden
        self.node_emb1 = nn.Parameter(torch.empty(self.num_nodes, adaptive_emb_dim))
        self.node_emb2 = nn.Parameter(torch.empty(adaptive_emb_dim, self.num_nodes))
        nn.init.xavier_uniform_(self.node_emb1)
        nn.init.xavier_uniform_(self.node_emb2)
        self.mix_alphas = nn.ParameterList([nn.Parameter(torch.tensor([float(mix_alpha)])) for _ in range(num_dilation_layers)])
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        for layer_idx in range(num_dilation_layers):
            dilation = dilation_base ** layer_idx
            layer_in_channels = in_channels if layer_idx == 0 else residual_channels
            self.filter_convs.append(nn.Conv1d(layer_in_channels, dilation_channels, kernel_size=2, dilation=dilation))
            self.gate_convs.append(nn.Conv1d(layer_in_channels, dilation_channels, kernel_size=2, dilation=dilation))
            self.residual_convs.append(nn.Conv1d(dilation_channels, residual_channels, kernel_size=1))
            self.skip_convs.append(nn.Conv1d(dilation_channels, residual_channels, kernel_size=1))
        self.decoder = nn.Sequential(nn.Linear(residual_channels, residual_channels), nn.GELU(), nn.Dropout(dropout), nn.Linear(residual_channels, horizon))

    def _batch_size(self, data):
        if hasattr(data, 'num_graphs'):
            return int(data.num_graphs)
        num_batched_nodes = int(data.x.shape[0])
        if num_batched_nodes % self.num_nodes != 0:
            raise ValueError(f'Expected node count to be a multiple of {self.num_nodes}, got {num_batched_nodes}.')
        return num_batched_nodes // self.num_nodes

    def _base_edges_from_batch(self, data):
        edge_index = data.edge_index
        edge_weight = getattr(data, 'edge_weight', None)
        mask = (edge_index[0] < self.num_nodes) & (edge_index[1] < self.num_nodes)
        base_edge_index = edge_index[:, mask]
        base_edge_weight = edge_weight[mask] if edge_weight is not None else None
        return (base_edge_index, base_edge_weight)

    def _build_static_adjacency(self, edge_index, edge_weight, *, device, dtype):
        if self.static_adj_cache is not None:
            return self.static_adj_cache
        adjacency = torch.zeros((self.num_nodes, self.num_nodes), device=device, dtype=dtype)
        src, dst = (edge_index[0], edge_index[1])
        if edge_weight is None:
            adjacency[src, dst] = 1.0
        else:
            adjacency[src, dst] = edge_weight.to(device=device, dtype=dtype)
        if self.add_self_loops:
            adjacency = adjacency + torch.eye(self.num_nodes, device=device, dtype=dtype)
        row_sum = adjacency.sum(dim=1, keepdim=True).clamp_min(1e-08)
        self.static_adj_cache = adjacency / row_sum
        return self.static_adj_cache

    def _adaptive_adjacency(self, *, device, dtype):
        emb1 = self.node_emb1.to(device=device, dtype=dtype)
        emb2 = self.node_emb2.to(device=device, dtype=dtype)
        adaptive = torch.relu(emb1 @ emb2)
        k = min(20, self.num_nodes)
        topk_values, topk_indices = torch.topk(adaptive, k, dim=1)
        mask = torch.zeros_like(adaptive, dtype=torch.bool)
        mask.scatter_(1, topk_indices, True)
        adaptive = adaptive.masked_fill(~mask, float('-inf'))
        return torch.softmax(adaptive, dim=-1)

    @staticmethod
    def _graph_mix(x, adjacency):
        return torch.einsum('nm,blmc->blnc', adjacency, x)

    def forward(self, data):
        batch_size = self._batch_size(data)
        num_batched_nodes, lookback, _ = data.x.shape
        if num_batched_nodes != batch_size * self.num_nodes:
            raise ValueError(f'Batched data does not match the configured node count: {num_batched_nodes} nodes for batch_size={batch_size}, num_nodes={self.num_nodes}.')
        device = data.x.device
        dtype = data.x.dtype
        dynamic_hist = data.x.reshape(batch_size, self.num_nodes, lookback, -1).permute(0, 2, 1, 3)
        static_h = self.static_encoder(data.static)
        static_h = static_h.reshape(batch_size, self.num_nodes, -1)
        static_hist = static_h.unsqueeze(1).expand(-1, lookback, -1, -1)
        x_hist = torch.cat([dynamic_hist, static_hist], dim=-1)
        base_edge_index, base_edge_weight = self._base_edges_from_batch(data)
        static_adjacency = self._build_static_adjacency(base_edge_index, base_edge_weight, device=device, dtype=dtype)
        adaptive_adjacency = self._adaptive_adjacency(device=device, dtype=dtype)
        x = x_hist.permute(0, 2, 3, 1).reshape(batch_size * self.num_nodes, -1, lookback)
        skip = None
        for layer_idx, (filter_conv, gate_conv, residual_conv, skip_conv) in enumerate(zip(self.filter_convs, self.gate_convs, self.residual_convs, self.skip_convs)):
            residual_input = x
            dilation = filter_conv.dilation[0]
            pad = dilation
            x_padded = F.pad(x, (pad, 0))
            filt = torch.tanh(filter_conv(x_padded))
            gate = torch.sigmoid(gate_conv(x_padded))
            x_t = filt * gate
            x_bnlc = x_t.reshape(batch_size, self.num_nodes, -1, lookback).permute(0, 3, 1, 2)
            x_static = self._graph_mix(x_bnlc, static_adjacency)
            x_adaptive = self._graph_mix(x_bnlc, adaptive_adjacency)
            alpha = torch.sigmoid(self.mix_alphas[layer_idx])
            x_mix = (1.0 - alpha) * x_static + alpha * x_adaptive
            x_mix = self.dropout(x_mix)
            x_mix = x_mix.permute(0, 2, 3, 1).reshape(batch_size * self.num_nodes, -1, lookback)
            skip_t = skip_conv(x_mix)
            skip = skip_t if skip is None else skip + skip_t
            residual_t = residual_conv(x_mix)
            x = residual_t if layer_idx == 0 else residual_t + residual_input
        if skip is None:
            raise RuntimeError('Graph WaveNet skip tensor was not created.')
        node_repr = torch.relu(skip[:, :, -1])
        node_log_rates = self.decoder(node_repr)
        batch_size = data.num_graphs
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class SpatialEdgeAttention(nn.Module):

    def __init__(self, node_dim, attention_hidden):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(node_dim * 2, attention_hidden), nn.GELU(), nn.Linear(attention_hidden, 1))

    def forward(self, x, edge_index):
        src, dst = edge_index
        edge_pair = torch.cat([x[src], x[dst]], dim=-1)
        return torch.sigmoid(self.scorer(edge_pair)).squeeze(-1)

class TemporalAttention(nn.Module):

    def __init__(self, hidden_dim, attention_hidden):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(hidden_dim, attention_hidden), nn.Tanh(), nn.Linear(attention_hidden, 1, bias=False))

    def forward(self, z_seq):
        scores = self.scorer(z_seq)
        weights = torch.softmax(scores, dim=1)
        return ((z_seq * weights).sum(dim=1), weights.squeeze(-1))

class MultimodalASTGCNForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, horizon, num_nodes=None, temporal_hidden=64, static_hidden=16, spatial_hidden=64, spatial_attention_hidden=64, temporal_attention_hidden=64, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.horizon = horizon
        self.spatial_hidden = spatial_hidden
        self.num_nodes = num_nodes
        self.temporal_encoder = nn.GRU(input_size=dynamic_dim, hidden_size=temporal_hidden, num_layers=2, dropout=dropout, batch_first=True, bidirectional=False)
        self.temporal_attention = TemporalAttention(hidden_dim=temporal_hidden, attention_hidden=temporal_attention_hidden)
        self.node_emb = nn.Embedding(num_nodes, static_hidden)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        self.input_projection = nn.Sequential(nn.Linear(temporal_hidden + static_hidden + static_hidden, spatial_hidden), nn.GELU(), nn.LayerNorm(spatial_hidden))
        self.spatial_attention = SpatialEdgeAttention(node_dim=spatial_hidden, attention_hidden=spatial_attention_hidden)
        self.spatial_gcn1 = GCNConv(spatial_hidden, spatial_hidden)
        self.spatial_norm1 = nn.LayerNorm(spatial_hidden)
        self.spatial_gcn2 = GCNConv(spatial_hidden, spatial_hidden)
        self.spatial_norm2 = nn.LayerNorm(spatial_hidden)
        self.decoder = nn.Sequential(nn.Linear(spatial_hidden, spatial_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(spatial_hidden, horizon))

    def forward(self, data):
        gru_out, _ = self.temporal_encoder(data.x)
        temporal_h, _ = self.temporal_attention(gru_out)
        temporal_h = F.dropout(temporal_h, p=self.dropout, training=self.training)
        static_h = self.static_encoder(data.static)
        node_ids = torch.arange(data.x.size(0), device=data.x.device) % self.num_nodes
        emb_h = self.node_emb(node_ids)
        node_input = torch.cat([temporal_h, static_h, emb_h], dim=-1)
        node_state = self.input_projection(node_input)
        spatial_score = self.spatial_attention(node_state, data.edge_index)
        if getattr(data, 'edge_weight', None) is not None:
            dynamic_edge_weight = data.edge_weight * spatial_score
        else:
            dynamic_edge_weight = spatial_score
        residual = node_state
        z = self.spatial_gcn1(node_state, data.edge_index, edge_weight=dynamic_edge_weight)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.spatial_norm1(z + residual)
        residual = z
        z = self.spatial_gcn2(z, data.edge_index, edge_weight=dynamic_edge_weight)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.spatial_norm2(z + residual)
        node_log_rates = self.decoder(z)
        batch_size = data.num_graphs
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class MultimodalGraphSAGEForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, horizon, agg_matrix, num_nodes=None, temporal_hidden=48, static_hidden=16, spatial_hidden=96, dropout=0.25):
        super().__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.register_buffer('agg_matrix', agg_matrix)
        self.num_states = agg_matrix.size(0)
        self.temporal_encoder = nn.GRU(input_size=dynamic_dim, hidden_size=temporal_hidden, num_layers=2, dropout=dropout, batch_first=True, bidirectional=False)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        self.node_emb = nn.Embedding(num_nodes, static_hidden)
        self.input_projection = nn.Linear(temporal_hidden + static_hidden + static_hidden, spatial_hidden)
        self.sage1 = SAGEConv(spatial_hidden, spatial_hidden)
        self.sage2 = SAGEConv(spatial_hidden, spatial_hidden)
        self.norm1 = nn.LayerNorm(spatial_hidden)
        self.norm2 = nn.LayerNorm(spatial_hidden)
        self.decoder = nn.Sequential(nn.Linear(spatial_hidden, spatial_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(spatial_hidden, horizon))

    def forward(self, data):
        _, hidden = self.temporal_encoder(data.x)
        temporal_h = hidden[-1]
        static_h = self.static_encoder(data.static)
        node_ids = torch.arange(data.x.size(0), device=data.x.device) % self.num_nodes
        emb_h = self.node_emb(node_ids)
        z = torch.cat([temporal_h, static_h, emb_h], dim=-1)
        z = self.input_projection(z)
        residual = z
        z = self.sage1(z, data.edge_index)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.norm1(z + residual)
        residual = z
        z = self.sage2(z, data.edge_index)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.norm2(z + residual)
        node_log_rates = self.decoder(z)
        batch_size = data.num_graphs
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class MultimodalGCNConvForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, horizon, agg_matrix, num_nodes=None, temporal_hidden=48, static_hidden=16, spatial_hidden=96, dropout=0.25):
        super().__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.register_buffer('agg_matrix', agg_matrix)
        self.num_states = agg_matrix.size(0)
        self.temporal_encoder = nn.GRU(input_size=dynamic_dim, hidden_size=temporal_hidden, num_layers=2, dropout=dropout, batch_first=True, bidirectional=False)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        self.node_emb = nn.Embedding(num_nodes, static_hidden)
        self.input_projection = nn.Linear(temporal_hidden + static_hidden + static_hidden, spatial_hidden)
        self.gcn1 = GCNConv(spatial_hidden, spatial_hidden, improved=False, cached=False, add_self_loops=True, normalize=True)
        self.gcn2 = GCNConv(spatial_hidden, spatial_hidden, improved=False, cached=False, add_self_loops=True, normalize=True)
        self.norm1 = nn.LayerNorm(spatial_hidden)
        self.norm2 = nn.LayerNorm(spatial_hidden)
        self.decoder = nn.Sequential(nn.Linear(spatial_hidden, spatial_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(spatial_hidden, horizon))

    def forward(self, data):
        _, hidden = self.temporal_encoder(data.x)
        temporal_h = hidden[-1]
        static_h = self.static_encoder(data.static)
        node_ids = torch.arange(data.x.size(0), device=data.x.device) % self.num_nodes
        emb_h = self.node_emb(node_ids)
        z = torch.cat([temporal_h, static_h, emb_h], dim=-1)
        z = self.input_projection(z)
        residual = z
        z = self.gcn1(z, data.edge_index, data.edge_weight)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.norm1(z + residual)
        residual = z
        z = self.gcn2(z, data.edge_index, data.edge_weight)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.norm2(z + residual)
        node_log_rates = self.decoder(z)
        batch_size = data.num_graphs
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class MultimodalDenseForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, num_nodes, horizon, static_hidden=16, dropout=0.1):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.horizon = int(horizon)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        in_channels = dynamic_dim + static_hidden
        self.dense_core = nn.Sequential(nn.Linear(in_channels, 60), nn.ReLU(), nn.Dropout(dropout), nn.Linear(60, 20), nn.ReLU(), nn.Dropout(dropout), nn.Linear(20, horizon))

    def forward(self, data):
        batch_size = data.num_graphs
        static_h = self.static_encoder(data.static)
        x_last = data.x[:, -1, :]
        x_combined = torch.cat([x_last, static_h], dim=-1)
        node_log_rates = self.dense_core(x_combined)
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class MultimodalLSTMForecaster(nn.Module):

    def __init__(self, dynamic_dim, static_dim, num_nodes, horizon, static_hidden=16, hidden_dim=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.horizon = int(horizon)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden))
        in_channels = dynamic_dim + static_hidden
        self.lstm = nn.LSTM(input_size=in_channels, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, horizon))

    def forward(self, data):
        batch_size = data.num_graphs
        num_batched_nodes, lookback, _ = data.x.shape
        static_h = self.static_encoder(data.static)
        static_hist = static_h.unsqueeze(1).expand(-1, lookback, -1)
        x_combined = torch.cat([data.x, static_hist], dim=-1)
        lstm_out, (h_n, c_n) = self.lstm(x_combined)
        last_time_step = lstm_out[:, -1, :]
        node_log_rates = self.decoder(last_time_step)
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)

class Chomp1d(nn.Module):
    """Slices the padded sequence to maintain causality."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TCNResidualBlock(nn.Module):
    """
    One TCN residual block with Causal Dilated Convolutions.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout1d(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout1d(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.norm1, self.relu1, self.drop1, self.conv2, self.chomp2, self.norm2, self.relu2, self.drop2)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class MultimodalTCNForecaster(nn.Module):
    """Multimodal TCN forecasting network with spatial node-to-state aggregation."""

    def __init__(self, dynamic_dim: int, static_dim: int, num_nodes: int, horizon: int=12, static_hidden: int=16, residual_channels: int=64, num_layers: int=4, dilation_base: int=2, kernel_size: int=2, dropout: float=0.1):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.horizon = int(horizon)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.GELU(), nn.LayerNorm(static_hidden), nn.Dropout(dropout))
        in_channels = dynamic_dim + static_hidden
        layers = []
        for i in range(num_layers):
            dilation_size = dilation_base ** i
            layers.append(TCNResidualBlock(in_channels=in_channels, out_channels=residual_channels, kernel_size=kernel_size, dilation=dilation_size, dropout=dropout))
            in_channels = residual_channels
        self.tcn_core = nn.Sequential(*layers)
        self.decoder = nn.Sequential(nn.Linear(residual_channels, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, horizon))

    def forward(self, data):
        batch_size = data.num_graphs
        static_feat = data.static
        if static_feat.dim() == 3:
            static_feat = static_feat.view(-1, static_feat.size(-1))
        static_h = self.static_encoder(static_feat)
        lookback = data.x.size(1)
        static_hist = static_h.unsqueeze(1).expand(-1, lookback, -1)
        x_combined = torch.cat([data.x, static_hist], dim=-1)
        x_tcn_in = x_combined.transpose(1, 2)
        tcn_out = self.tcn_core(x_tcn_in)
        last_step = tcn_out[:, :, -1]
        node_log_rates = self.decoder(last_step)
        node_log_rates_reshaped = node_log_rates.view(batch_size, self.num_nodes, -1)
        node_counts = torch.exp(node_log_rates_reshaped)
        return node_counts.reshape(batch_size * self.num_nodes, -1)
