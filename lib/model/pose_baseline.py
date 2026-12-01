# file: lib/model/pose_baselines.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from . import loss as loss_module           # già usato nel tuo DSTformerPL
from lib.losses.gaussian_nll import gaussian_nll_loss
from lib.utils.metrics import BodyAngleCalculator
from lib.utils.markers_names_move4d import markers_names
from .baselines_extra import (
    TCNBaseline,
    DilatedCNNBaseline,
    LocalAttentionTransformerBaseline,
    LinformerBaseline,
    MambaBaseline,
    S4Baseline,
    STGCNBaseline,
    GCNAttnBaseline,
    CNNAttnBaseline,
    CNNMambaBaseline,
    CNNS4Baseline,
)

# ---------- 1. Modelli “core” ------------------------------------------------

# pose_baselines_lit.py
import torch, torch.nn as nn
import math

# ---------- 1. MLP -----------------------------------------------------------
class MLPBaseline(nn.Module):
    """
    Frame-wise MLP (fonte: Sensors 2024, sec. 2.3.1).
    Inp:  (B,F,J_in*3+meta)  Out: (B,F,J_out*3)
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 dim_in=3, dim_out=3,
                 use_meta=False, drop_rate=0.1):
        super().__init__()
        meta = 3 if use_meta else 0        # height, weight, sex
        self.in_dim  = num_joints_in * dim_in + meta
        self.out_dim = num_joints_out * dim_out

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, 256), nn.BatchNorm1d(256),
            nn.Tanh(), nn.Dropout(drop_rate),

            nn.Linear(256, 128), nn.BatchNorm1d(128),
            nn.ReLU(), nn.Dropout(drop_rate),

            nn.Linear(128, 224), nn.BatchNorm1d(224),
            nn.ReLU(), nn.Dropout(drop_rate),

            nn.Linear(224, self.out_dim)
        )

    def forward(self, x, meta=None):
        # x:(B,F,J,C)   meta facoltativo:(B,F,3)
        B,F,J,C = x.shape
        x = x.reshape(B*F, J*C)
        if meta is not None:
            meta = meta.reshape(B*F, -1)
            x = torch.cat([x, meta], -1)
        y = self.net(x).view(B, F, -1, C)
        return y

# ---------- 2. LSTM ----------------------------------------------------------
class LSTMBaseline(nn.Module):
    """
    2-layer LSTM da 128 unit (fonte: Sensors 2024, sec. 2.3.2).
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 dim_in=3, dim_out=3,
                 hidden_size=128, num_layers=2,
                 drop_rate=0.1,
                 output_variance=False,
                 var_mode="per_coord"):
        super().__init__()
        self.in_dim = num_joints_in * dim_in
        self.num_joints_out = num_joints_out
        self.dim_out = dim_out
        self.output_variance = output_variance
        self.var_mode = var_mode

        self.mu_dim = num_joints_out * dim_out
        if output_variance:
            if var_mode == "per_coord":
                self.log_var_dim = self.mu_dim
            elif var_mode == "per_landmark":
                self.log_var_dim = num_joints_out
            else:
                raise ValueError(f"Unknown var_mode '{var_mode}'")
            self.out_dim = self.mu_dim + self.log_var_dim
        else:
            self.log_var_dim = 0
            self.out_dim = self.mu_dim

        self.lstm = nn.LSTM(
            input_size=self.in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=drop_rate)

        self.head = nn.Linear(hidden_size, self.out_dim)

    def forward(self, x, **_):
        # x: (B,F,J,C)
        B,F,J,C = x.shape
        x = x.view(B, F, J*C)
        y, _ = self.lstm(x)
        y = self.head(y)
        if self.output_variance:
            mu_flat = y[..., :self.mu_dim]
            log_var_flat = y[..., self.mu_dim:]
            mu = mu_flat.view(B, F, self.num_joints_out, self.dim_out)
            if self.var_mode == "per_coord":
                log_var = log_var_flat.view(B, F, self.num_joints_out, self.dim_out)
            else:
                log_var = log_var_flat.view(B, F, self.num_joints_out, 1)
            return mu, log_var
        y = y.view(B, F, self.num_joints_out, self.dim_out)
        return y

# ---------- 2b. GRU ---------------------------------------------------------
class GRUBaseline(nn.Module):
    """
    2-layer GRU baseline (same interface as LSTMBaseline).
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 dim_in=3, dim_out=3,
                 hidden_size=128, num_layers=2,
                 drop_rate=0.1):
        super().__init__()
        self.in_dim = num_joints_in * dim_in
        self.out_dim = num_joints_out * dim_out

        self.gru = nn.GRU(
            input_size=self.in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=drop_rate if num_layers > 1 else 0.0,
        )

        self.head = nn.Linear(hidden_size, self.out_dim)

    def forward(self, x, **_):
        B, F, J, C = x.shape
        x = x.view(B, F, J * C)
        y, _ = self.gru(x)
        y = self.head(y).view(B, F, -1, C)
        return y

# ---------- 2c. SRU ---------------------------------------------------------
class SRULayer(nn.Module):
    """
    Simple SRU layer (CPU/GPU friendly, no custom CUDA kernels).
    """
    def __init__(self, input_size, hidden_size, drop_rate=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 3)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x, c0=None):
        B, F, _ = x.shape
        u = self.linear(x)  # (B, F, 3H)
        x_tilde, f, r = torch.chunk(u, 3, dim=-1)
        f = torch.sigmoid(f)
        r = torch.sigmoid(r)

        c_prev = x.new_zeros(B, self.hidden_size) if c0 is None else c0
        h_out = []
        for t in range(F):
            c_prev = f[:, t] * c_prev + (1.0 - f[:, t]) * x_tilde[:, t]
            h_t = r[:, t] * torch.tanh(c_prev) + (1.0 - r[:, t]) * x_tilde[:, t]
            h_out.append(self.dropout(h_t))

        h = torch.stack(h_out, dim=1)
        return h


class SRUBaseline(nn.Module):
    """
    SRU baseline with configurable depth.
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 dim_in=3, dim_out=3,
                 hidden_size=128, num_layers=2,
                 drop_rate=0.1):
        super().__init__()
        self.in_dim = num_joints_in * dim_in
        self.out_dim = num_joints_out * dim_out

        self.input_proj = nn.Linear(self.in_dim, hidden_size)
        self.layers = nn.ModuleList([
            SRULayer(hidden_size, hidden_size, drop_rate=drop_rate)
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(hidden_size, self.out_dim)

    def forward(self, x, **_):
        B, F, J, C = x.shape
        x = x.view(B, F, J * C)
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h)
        y = self.head(h).view(B, F, -1, C)
        return y

# ---------- 3. MotionMixer --------------------------------------------------
class MotionMixerBlock(nn.Module):
    def __init__(self, num_frames, dim, mlp_ratio=4.0, drop_rate=0.1):
        super().__init__()
        token_dim = max(1, int(num_frames * mlp_ratio))
        channel_dim = max(1, int(dim * mlp_ratio))

        self.norm_t = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_frames, token_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(token_dim, num_frames),
            nn.Dropout(drop_rate),
        )

        self.norm_c = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(channel_dim, dim),
            nn.Dropout(drop_rate),
        )

    def forward(self, x):
        # x: (B, F, D)
        y = self.norm_t(x).transpose(1, 2)  # (B, D, F)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y

        z = self.norm_c(x)
        z = self.channel_mlp(z)
        x = x + z
        return x


class MotionMixerBaseline(nn.Module):
    """
    MLP-Mixer style temporal baseline.
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 num_frames,
                 dim_in=3, dim_out=3,
                 dim_feat=256, depth=4,
                 mlp_ratio=4.0, drop_rate=0.1):
        super().__init__()
        self.in_dim = num_joints_in * dim_in
        self.out_dim = num_joints_out * dim_out
        self.num_frames = num_frames

        self.proj_in = nn.Linear(self.in_dim, dim_feat)
        self.blocks = nn.ModuleList([
            MotionMixerBlock(num_frames, dim_feat, mlp_ratio=mlp_ratio, drop_rate=drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim_feat)
        self.head = nn.Linear(dim_feat, self.out_dim)

    def forward(self, x, **_):
        B, F, J, C = x.shape
        if F != self.num_frames:
            raise ValueError(f"MotionMixer expects {self.num_frames} frames, got {F}")
        x = x.view(B, F, J * C)
        x = self.proj_in(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        y = self.head(x).view(B, F, -1, C)
        return y

# ---------- 4. SiMLPe -------------------------------------------------------
class SiMLPeBaseline(nn.Module):
    """
    Simple MLP baseline with temporal mixing + channel MLP.
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 num_frames,
                 dim_in=3, dim_out=3,
                 hidden_dim=256,
                 drop_rate=0.1):
        super().__init__()
        self.in_dim = num_joints_in * dim_in
        self.out_dim = num_joints_out * dim_out
        self.num_frames = num_frames

        self.temporal_mlp = nn.Sequential(
            nn.Linear(num_frames, num_frames),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(num_frames, num_frames),
            nn.Dropout(drop_rate),
        )
        self.channel_mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, x, **_):
        B, F, J, C = x.shape
        if F != self.num_frames:
            raise ValueError(f"SiMLPe expects {self.num_frames} frames, got {F}")
        x = x.view(B, F, J * C)
        x = self.temporal_mlp(x.transpose(1, 2)).transpose(1, 2)
        y = self.channel_mlp(x).view(B, F, -1, C)
        return y

# ---------- 3. Transformer ---------------------------------------------------
class TransformerBaseline(nn.Module):
    """
    Encoder (6 layer, 14 heads) come in lifting.pdf](file-service://file-Epyw9UUMgNAjV9WAPBuMrt)
    """
    def __init__(self,
                 num_joints_in, num_joints_out,
                 dim_in=3, dim_out=3,
                 d_model=256, nhead=8,
                 num_layers=6, dim_ff=1024,
                 drop_rate=0.1, max_len=512,
                 head_drop_rate=None,
                 output_variance=False,
                 var_mode="per_coord"):
        super().__init__()
        self.in_dim  = num_joints_in * dim_in
        self.num_joints_out = num_joints_out
        self.dim_out = dim_out
        self.output_variance = output_variance
        self.var_mode = var_mode

        self.mu_dim = num_joints_out * dim_out
        if output_variance:
            if var_mode == "per_coord":
                self.log_var_dim = self.mu_dim
            elif var_mode == "per_landmark":
                self.log_var_dim = num_joints_out
            else:
                raise ValueError(f"Unknown var_mode '{var_mode}'")
            self.out_dim = self.mu_dim + self.log_var_dim
        else:
            self.log_var_dim = 0
            self.out_dim = self.mu_dim

        self.proj_in = nn.Conv1d(self.in_dim, d_model, kernel_size=1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=drop_rate,
            batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.head_dropout = nn.Dropout(drop_rate if head_drop_rate is None else head_drop_rate)
        self.head = nn.Linear(d_model, self.out_dim)

        # sinusoidal PE
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) *
                        (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # (max_len,d_model)

    def forward(self, x, **_):
        # x: (B,F,J,C)  -> (B,F,d_model)
        B,F,J,C = x.shape
        x = x.view(B, F, J*C).transpose(1,2)   # (B,in_dim,F)
        x = self.proj_in(x).transpose(1,2)     # (B,F,d_model)
        x = x + self.pe[:F]
        y = self.encoder(x)
        y = self.head_dropout(y)
        y = self.head(y)
        if self.output_variance:
            mu_flat = y[..., :self.mu_dim]
            log_var_flat = y[..., self.mu_dim:]
            mu = mu_flat.view(B, F, self.num_joints_out, self.dim_out)
            if self.var_mode == "per_coord":
                log_var = log_var_flat.view(B, F, self.num_joints_out, self.dim_out)
            else:
                log_var = log_var_flat.view(B, F, self.num_joints_out, 1)
            return mu, log_var
        return y.view(B, F, self.num_joints_out, self.dim_out)


# ---------- 2. Lightning Module “universale” ---------------------------------

class PoseBaselinePL(pl.LightningModule):
    """
    Wrapper Lightning per MLP, RNN e Mixer con stessa logica
    di training / valid / test del tuo DSTformerPL.
    """
    def __init__(self,
                 model_type="mlp",              # mlp | lstm | gru | sru | transformer | motion_mixer | simlpe | tcn | dilated_cnn | local_attn_transformer | linformer | mamba | s4 | stgcn | gcn_attn | cnn_attn | cnn_mamba | cnn_s4
                 frame_window=243,              # lunghezza sequenza in input
                 num_joints_in=17,
                 num_joints_out=25,
                 dim_in=3, dim_out=3,
                 output_variance=False,
                 var_mode="per_coord",
                 log_var_min=-10.0,
                 log_var_max=10.0,
                 var_eps=1e-6,
                 sigma_min_mm=1.0,
                 sigma_max_mm=100.0,
                 var_warmup_epochs=0,
                 var_init_sigma_mm=10.0,
                 log_var_squash=False,
                 optimizer_config=None,
                 scheduler_config=None,
                 loss_config=None,
                 metrics_fn="mpjpe",
                 predictions_output_dir=None,
                 dataset_type="amass",
                 amass_label_order="legacy",    # legacy | canonical (see lib/model/loss.py)
                 **model_hparams):
        super().__init__()
        self.save_hyperparameters()
        self.amass_label_order = amass_label_order

        self.output_variance = output_variance
        self.var_mode = var_mode
        self.var_eps = float(var_eps)
        self.var_warmup_epochs = int(var_warmup_epochs)
        self.var_init_sigma_mm = float(var_init_sigma_mm)
        self.log_var_squash = bool(log_var_squash)

        if sigma_min_mm is not None and sigma_max_mm is not None:
            sigma_min_m = float(sigma_min_mm) / 1000.0
            sigma_max_m = float(sigma_max_mm) / 1000.0
            self.log_var_min = float(torch.log(torch.tensor(sigma_min_m ** 2)))
            self.log_var_max = float(torch.log(torch.tensor(sigma_max_m ** 2)))
        else:
            self.log_var_min = float(log_var_min)
            self.log_var_max = float(log_var_max)

        # --- crea il modello scelto -----------------
        model_type = model_type.lower().replace("-", "_")
        if model_type in {"motionmixer", "motion_mixer"}:
            model_type = "motion_mixer"
        elif model_type in {"simlpe", "simlpe_baseline"}:
            model_type = "simlpe"
        elif model_type in {"dilatedcnn"}:
            model_type = "dilated_cnn"
        elif model_type in {"local_attn", "local_attention"}:
            model_type = "local_attn_transformer"
        elif model_type in {"efficient_local_attn"}:
            model_type = "local_attn_transformer"
        elif model_type in {"linformer_transformer"}:
            model_type = "linformer"
        elif model_type in {"st_gcn"}:
            model_type = "stgcn"
        elif model_type in {"gcn_attention", "gcn_attn"}:
            model_type = "gcn_attn"
        elif model_type in {"cnn_attention"}:
            model_type = "cnn_attn"
        elif model_type in {"ssm_mamba", "mamba_ssm"}:
            model_type = "mamba"
        elif model_type in {"ssm_s4", "s4_ssm"}:
            model_type = "s4"
        elif model_type in {"cnn_ssm_mamba"}:
            model_type = "cnn_mamba"
        elif model_type in {"cnn_ssm_s4"}:
            model_type = "cnn_s4"

        if self.output_variance and model_type not in {"lstm", "transformer"}:
            raise ValueError("output_variance is currently supported only for LSTM and Transformer baselines.")

        if model_type == "mlp":
            self.model = MLPBaseline(num_joints_in, num_joints_out,
                                     dim_in=dim_in, dim_out=dim_out,
                                     **model_hparams)
        elif model_type == "lstm":
            self.model = LSTMBaseline(num_joints_in, num_joints_out,
                                       dim_in=dim_in, dim_out=dim_out,
                                       output_variance=self.output_variance,
                                       var_mode=self.var_mode,
                                       **model_hparams)
        elif model_type == "gru":
            self.model = GRUBaseline(num_joints_in, num_joints_out,
                                      dim_in=dim_in, dim_out=dim_out,
                                      **model_hparams)
        elif model_type == "sru":
            self.model = SRUBaseline(num_joints_in, num_joints_out,
                                      dim_in=dim_in, dim_out=dim_out,
                                      **model_hparams)
        elif model_type == "transformer":
            self.model = TransformerBaseline(num_joints_in, num_joints_out,
                                             dim_in=dim_in, dim_out=dim_out,
                                             max_len=frame_window,
                                             output_variance=self.output_variance,
                                             var_mode=self.var_mode,
                                             **model_hparams)
        elif model_type == "motion_mixer":
            self.model = MotionMixerBaseline(num_joints_in, num_joints_out,
                                             num_frames=frame_window,
                                             dim_in=dim_in, dim_out=dim_out,
                                             **model_hparams)
        elif model_type == "simlpe":
            self.model = SiMLPeBaseline(num_joints_in, num_joints_out,
                                        num_frames=frame_window,
                                        dim_in=dim_in, dim_out=dim_out,
                                        **model_hparams)
        elif model_type == "tcn":
            self.model = TCNBaseline(num_joints_in, num_joints_out,
                                     dim_in=dim_in, dim_out=dim_out,
                                     **model_hparams)
        elif model_type == "dilated_cnn":
            self.model = DilatedCNNBaseline(num_joints_in, num_joints_out,
                                            dim_in=dim_in, dim_out=dim_out,
                                            **model_hparams)
        elif model_type == "local_attn_transformer":
            self.model = LocalAttentionTransformerBaseline(num_joints_in, num_joints_out,
                                                           dim_in=dim_in, dim_out=dim_out,
                                                           **model_hparams)
        elif model_type == "linformer":
            self.model = LinformerBaseline(num_joints_in, num_joints_out,
                                           dim_in=dim_in, dim_out=dim_out,
                                           **model_hparams)
        elif model_type == "mamba":
            self.model = MambaBaseline(num_joints_in, num_joints_out,
                                       dim_in=dim_in, dim_out=dim_out,
                                       **model_hparams)
        elif model_type == "s4":
            self.model = S4Baseline(num_joints_in, num_joints_out,
                                    dim_in=dim_in, dim_out=dim_out,
                                    **model_hparams)
        elif model_type == "stgcn":
            self.model = STGCNBaseline(num_joints_in, num_joints_out,
                                       dim_in=dim_in, dim_out=dim_out,
                                       **model_hparams)
        elif model_type == "gcn_attn":
            self.model = GCNAttnBaseline(num_joints_in, num_joints_out,
                                         dim_in=dim_in, dim_out=dim_out,
                                         **model_hparams)
        elif model_type == "cnn_attn":
            self.model = CNNAttnBaseline(num_joints_in, num_joints_out,
                                         dim_in=dim_in, dim_out=dim_out,
                                         **model_hparams)
        elif model_type == "cnn_mamba":
            self.model = CNNMambaBaseline(num_joints_in, num_joints_out,
                                          dim_in=dim_in, dim_out=dim_out,
                                          **model_hparams)
        elif model_type == "cnn_s4":
            self.model = CNNS4Baseline(num_joints_in, num_joints_out,
                                       dim_in=dim_in, dim_out=dim_out,
                                       **model_hparams)
        else:
            raise ValueError(f"Unknown model_type '{model_type}'")

        # --- loss & metric identici a DSTformerPL ---
        self.dataset_type = dataset_type
        self.loss_config = loss_config or {}
        self.lambda_3d_velocity = self.loss_config.get("lambda_3d_velocity", 0.0)
        self.lambda_bone_length_prior = self.loss_config.get("lambda_bone_length_prior", 0.0)
        self.lambda_bone_orientation = self.loss_config.get("lambda_bone_orientation", 0.0)
        self.lambda_mse = self.loss_config.get("lambda_mse", 0.0)
        self.lambda_mu_mse = self.loss_config.get("lambda_mu_mse", 0.0)
        self.lambda_var_reg = self.loss_config.get("lambda_var_reg", 0.0)
        self.var_reg_mode = self.loss_config.get("var_reg_mode", "none")

        self.loss_3d_pos = getattr(loss_module, "masked_mpjpe", F.mse_loss)
        self.loss_3d_velocity = getattr(loss_module, "masked_loss_velocity", F.mse_loss)
        self.loss_bone_length_prior = getattr(loss_module, "loss_bone_length_prior", F.mse_loss)
        self.loss_bone_orientation = getattr(loss_module, "loss_bone_orientation", F.mse_loss)
        self.loss_mse = F.mse_loss

        if hasattr(loss_module, metrics_fn):
            self.metrics_fn = getattr(loss_module, metrics_fn)
        else:
            raise ValueError(f"metrics_fn '{metrics_fn}' non trovato in loss_module")

        if self.dataset_type == "amass":
            # legacy: index pairs used by every model trained before the
            # 2026-11-27 order fix (mixed label orders); canonical: labels
            # reordered by AMASSDataModule(label_order="canonical").
            if self.amass_label_order == "canonical":
                self.segments = getattr(loss_module, "AMASS_SEGMENTS", None)
            else:
                self.segments = getattr(loss_module, "AMASS_SEGMENTS_LEGACY", None)
        else:
            self.segments = getattr(loss_module, "SEGMENTS", None)

        if self.segments is None:
            raise ValueError(f"Segments not found for dataset_type='{self.dataset_type}'")

        # optim & sched
        self.optimizer_config = optimizer_config or {
            "name": "adamw",
            "params": {"lr": 5e-4, "weight_decay": 0.05}
        }
        self.scheduler_config = scheduler_config or {"name": "none", "params": {}}

        # prediction dump
        self.predictions_output_dir = predictions_output_dir
        self.raw_predictions = []

    # ---------- common forward ----------
    def _squash_log_var(self, raw_log_var):
        """
        Map an unbounded log-variance head output into [log_var_min, log_var_max].

        A hard ``clamp`` has exactly zero gradient outside the interval, so a
        head that once saturates at a bound can never recover. The sigmoid
        squash keeps the same bounds while remaining differentiable
        everywhere. A raw output of 0 maps to the midpoint of the interval.
        """
        span = self.log_var_max - self.log_var_min
        return self.log_var_min + span * torch.sigmoid(raw_log_var)

    def forward(self, x, **kwargs):
        out = self.model(x, **kwargs)
        if self.output_variance and self.log_var_squash and isinstance(out, (tuple, list)):
            mu, log_var = out
            return mu, self._squash_log_var(log_var)
        return out

    # ---------- loss helper -------------
    def _masked_mse(self, pred, gt, mask):
        diff2 = (pred - gt) ** 2
        mask = mask.unsqueeze(-1).to(dtype=pred.dtype)
        diff2 = diff2 * mask
        denom = mask.sum() * pred.size(-1)
        return diff2.sum() / (denom + self.var_eps)

    def _variance_regularization(self, log_var, mask):
        if self.lambda_var_reg <= 0 or self.var_reg_mode == "none":
            return log_var.new_tensor(0.0)
        log_var = log_var.clamp(min=self.log_var_min, max=self.log_var_max)
        if self.var_reg_mode == "log_var_l2":
            reg = log_var ** 2
        elif self.var_reg_mode == "var_mean":
            reg = torch.exp(log_var)
        else:
            return log_var.new_tensor(0.0)
        mask = mask.unsqueeze(-1).to(dtype=log_var.dtype)
        reg = reg * mask
        denom = mask.sum() * log_var.size(-1)
        return reg.sum() / (denom + self.var_eps)

    def _init_log_var(self, like_tensor):
        sigma_m = self.var_init_sigma_mm / 1000.0
        log_var_value = float(torch.log(torch.tensor(sigma_m ** 2)))
        if self.var_mode == "per_coord":
            shape = like_tensor.shape
        else:
            shape = like_tensor.shape[:-1] + (1,)
        return like_tensor.new_full(shape, log_var_value)

    def _compute_total_loss(self, pred, gt, mask, log_var=None):
        if log_var is not None:
            l_pos = gaussian_nll_loss(
                pred,
                log_var,
                gt,
                mask=mask,
                clamp_min=self.log_var_min,
                clamp_max=self.log_var_max,
                eps=self.var_eps,
            )
        else:
            l_pos = self.loss_3d_pos(pred, gt, mask=mask)
        l_vel = self.lambda_3d_velocity * self.loss_3d_velocity(pred, gt, mask=mask)
        l_len = self.lambda_bone_length_prior * self.loss_bone_length_prior(
            pred, gt, mask=mask, segments=self.segments
        )
        l_ori = self.lambda_bone_orientation * self.loss_bone_orientation(
            pred, gt, mask=mask, segments=self.segments
        )
        
        # MSE loss - apply mask by setting masked positions to 0
        if self.lambda_mse > 0:
            pred_masked = pred * mask.unsqueeze(-1)
            gt_masked = gt * mask.unsqueeze(-1)
            l_mse = self.lambda_mse * self.loss_mse(pred_masked, gt_masked)
        else:
            l_mse = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            
        mu_mse = pred.new_tensor(0.0)
        var_reg = pred.new_tensor(0.0)
        if log_var is not None:
            if self.lambda_mu_mse > 0:
                mu_mse = self.lambda_mu_mse * self._masked_mse(pred, gt, mask)
            if self.lambda_var_reg > 0:
                var_reg = self.lambda_var_reg * self._variance_regularization(log_var, mask)

        total_loss = l_pos + l_vel + l_len + l_ori + l_mse + mu_mse + var_reg
        loss_parts = {
            "3d_pos": l_pos,
            "3d_vel": l_vel,
            "bone_len": l_len,
            "bone_ori": l_ori,
            "mse": l_mse,
            "mu_mse": mu_mse,
            "var_reg": var_reg,
        }
        
        return total_loss, loss_parts

    # ---------- steps -------------------
    def _shared_step(self, batch, stage):
        kp3d, al = batch["kp3d"], batch["al"]
        mask_al = batch.get("al_mask")
        if mask_al is None:
            raise ValueError("Missing 'al_mask' in batch. Provide explicit masks in the dataloader.")

        pred = self(kp3d)
        if self.output_variance:
            mu, log_var = pred
            if self.var_warmup_epochs > 0 and self.current_epoch < self.var_warmup_epochs:
                log_var = self._init_log_var(mu)
            mpjpe = self.metrics_fn(mu, al, mask=mask_al)
            loss, parts = self._compute_total_loss(mu, al, mask_al, log_var=log_var)
        else:
            mpjpe = self.metrics_fn(pred, al, mask=mask_al)
            loss, parts = self._compute_total_loss(pred, al, mask_al)

        self.log(f"{stage}_loss", loss, batch_size=len(kp3d), prog_bar=True)
        self.log(f"{stage}_mpjpe", mpjpe, batch_size=len(kp3d), prog_bar=True)
        
        # Log individual loss components if they are significant
        if self.output_variance:
            self.log(f"{stage}_nll", parts["3d_pos"], batch_size=len(kp3d))
            if self.lambda_mu_mse > 0:
                self.log(f"{stage}_mu_mse", parts["mu_mse"], batch_size=len(kp3d))
            if self.lambda_var_reg > 0:
                self.log(f"{stage}_var_reg", parts["var_reg"], batch_size=len(kp3d))
        if self.lambda_mse > 0:
            self.log(f"{stage}_mse_loss", parts["mse"], batch_size=len(kp3d))
            
        return loss

    def training_step(self, batch, batch_idx):   return self._shared_step(batch, "train")
    def validation_step(self, batch, batch_idx): return self._shared_step(batch, "val")
    def test_step(self, batch, batch_idx):       return self._shared_step(batch, "test")

    # ---------- optimizers --------------
    def configure_optimizers(self):
        # optimizer
        opt_cfg = self.optimizer_config
        opt_class = {"adamw": torch.optim.AdamW,
                     "adam": torch.optim.Adam,
                     "sgd": torch.optim.SGD,
                     "rmsprop": torch.optim.RMSprop}[opt_cfg["name"].lower()]
        optimizer = opt_class(self.parameters(), **opt_cfg["params"])

        # scheduler (optional)
        sched_cfg = self.scheduler_config
        if sched_cfg["name"] in ("", "none", None):
            return {"optimizer": optimizer}

        sched_class = {
            "step": torch.optim.lr_scheduler.StepLR,
            "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
            "cosine_warmup": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
            "reduce_on_plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
            "one_cycle": torch.optim.lr_scheduler.OneCycleLR
        }[sched_cfg["name"].lower()]
        scheduler = sched_class(optimizer, **sched_cfg["params"])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": sched_cfg.get("interval", "epoch"),
                "frequency": sched_cfg.get("frequency", 1),
                "monitor": sched_cfg.get("monitor", "val_loss")
            }
        }
