"""
AdaLN for GVP nodes with a shared router latent and lightweight heads.
"""


import math
import torch
import torch.nn as nn
from typing import Optional, Tuple
from torch_scatter import scatter_mean
import torch_scatter

class AdaLNZero(nn.Module):
    """
    Conditional AdaLN for scalar-vector GVP features.

    Design:
    1. Base scalar AdaLN from SMILES only.
    2. Learnable invariant readout from ligand node states.
    3. Scalar state modulation plus decoupled scalar/vector residual scaling.
    """
    def __init__(self,
                 node_scalar_dim: int,
                 node_vector_dim: int,
                 smiles_dim: int = 768,
                 time_dim: int = 128,
                 hidden_dim: int = 256):
        super().__init__()

        self.d_s = node_scalar_dim
        self.d_v = node_vector_dim
        self.norm_h = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        
        self.norm_s = nn.LayerNorm(self.d_s, elementwise_affine=False)
        self.projector = nn.Sequential(
            nn.SiLU(),
            nn.Linear(smiles_dim, 2 * self.d_s)
        )
        nn.init.constant_(self.projector[-1].weight, 0.)
        nn.init.constant_(self.projector[-1].bias, 0.)
        
        self.v_norm_layer = nn.LayerNorm(self.d_v)
        
        # DeepSets-style invariant readout: phi([scalar, vector_norm]) -> pool -> rho.
        node_inv_dim = self.d_s + self.d_v
        self.node_readout = nn.Sequential(
            nn.Linear(node_inv_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )

        self.time_gate = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid() 
        )

        
        struct_dim = 3 * hidden_dim + 1
        
        self.struct_proj = nn.Sequential(
            nn.Linear(struct_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        cond_dim = smiles_dim + time_dim


        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.router_fuse = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.struct_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, 1),
            nn.Sigmoid() 
        )

        def _init_gate_head(head: nn.Linear):
            # Small non-zero weights keep modulation near identity at startup
            nn.init.trunc_normal_(head.weight, std=0.02)
            nn.init.constant_(head.bias, 0.)

        
        self.state_head = nn.Linear(hidden_dim, self.d_s)
        _init_gate_head(self.state_head)

        self.update_s_head = nn.Linear(hidden_dim, self.d_s)
        _init_gate_head(self.update_s_head)

        self.update_v_head = nn.Linear(hidden_dim, self.d_v)
        _init_gate_head(self.update_v_head)
        self.norm_cond = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm_struct = nn.LayerNorm(hidden_dim, elementwise_affine=False)


        self.warmup = 0.1

    def forward(self,
                x: Tuple[torch.Tensor, torch.Tensor],
                smiles: torch.Tensor,
                batch_idx: torch.Tensor,
                time_emb: torch.Tensor,
                progress: Optional[float] = None) -> Tuple[
                    Tuple[torch.Tensor, torch.Tensor],
                    dict
                ]:
        s, V = x
        B = smiles.shape[0]
        batch_idx = batch_idx.to(torch.long)

        
        norm_s = self.norm_s(s)
        gamma, beta = self.projector(smiles).chunk(2, dim=-1)
        s_base = norm_s * (1.0 + torch.tanh(gamma[batch_idx])) + beta[batch_idx]
        

        v_norm = torch.norm(V, dim=-1)                  # [N, d_v]
        v_norm_normalized = self.v_norm_layer(v_norm)   
        node_inv = torch.cat([norm_s, v_norm_normalized], dim=-1)
        node_latent = self.node_readout(node_inv)
        z_mean = scatter_mean(node_latent, batch_idx, dim=0, dim_size=B)
        
        
        z_max, _ = torch_scatter.scatter_max(node_latent, batch_idx, dim=0, dim_size=B)
        z_max = torch.where(z_max == float('-inf'), torch.zeros_like(z_max), z_max)
        z_sq_mean = scatter_mean(node_latent ** 2, batch_idx, dim=0, dim_size=B)
        
        z_std = torch.sqrt((z_sq_mean - z_mean ** 2).clamp_min(1e-6))

        node_count = torch.bincount(batch_idx, minlength=B).to(
            device=norm_s.device,
            dtype=norm_s.dtype
        ).clamp_min(1.).unsqueeze(-1)
        
        z_struct = torch.cat([z_mean, z_max, z_std, torch.log(node_count)], dim=-1)
        
        cond_inputs = torch.cat([smiles, time_emb], dim=-1)

        if progress is None:
            if self.training:
                
                p = 1.0 
            else:
                
                raise ValueError(
                    "AdaLN progress must be provided during inference. "
                    "Check your model.sample() or solver loop."
                )
        else:
            p = max(0.0, min(1.0, float(progress)))

        
        if p < self.warmup:
            w = 0.5 * (1 - math.cos(p / self.warmup * math.pi))
        else:
            w = 1.0

        h_struct = self.struct_proj(z_struct)
        h_cond = self.cond_proj(cond_inputs)
        h_cond_hat = self.norm_cond(h_cond)
        h_struct_hat = self.norm_struct(h_struct)
        
        t_gate = self.time_gate(time_emb)
        
        c_gate = self.struct_gate(torch.cat([h_cond_hat, h_struct_hat], dim=-1))
        
        h_fused = self.router_fuse(h_cond_hat + t_gate * c_gate * h_struct_hat)
        h = self.norm_h(h_fused)
        def soft_bound(x, scale=0.9):
            return x / (1.0 + torch.abs(x)) * scale


        state_s_raw = self.state_head(h)

        update_s_raw = self.update_s_head(h)
        update_v_raw = self.update_v_head(h)

        alpha_s_state = 1.0 + w * soft_bound(state_s_raw, 0.5)  
        alpha_s_update = 1.0 + w * soft_bound(update_s_raw, 0.9) 
        alpha_v_update = 1.0 + w * soft_bound(update_v_raw, 0.9) 
        alpha_s_state_exp = alpha_s_state[batch_idx]
        alpha_s_update_exp = alpha_s_update[batch_idx]
        alpha_v_update_exp = alpha_v_update[batch_idx]

        
        s_out = s_base + norm_s * (alpha_s_state_exp - 1.0)

        
        V_out = V

        gates = {
            "gamma":gamma,
            "beta":beta,
            "state_s_raw": state_s_raw,     # [B, d_s]
            "update_s_raw": update_s_raw,   # [B, d_s]
            "update_v_raw": update_v_raw,   # [B, d_v]
            "alpha_s_state": alpha_s_state, # [B, d_s]
            "alpha_s_update": alpha_s_update, 
            "alpha_v_update": alpha_v_update,
            "state_s": alpha_s_state_exp,  
            "update_s": alpha_s_update_exp,
            "update_v": alpha_v_update_exp,
            "t_gate": t_gate[batch_idx],   
            "c_gate": c_gate[batch_idx]
        }

        return (s_out, V_out), gates

class AdaLNForGVP(nn.Module):

    def __init__(
        self,
        node_scalar_dim: int,
        node_vector_dim: int,
        smiles_dim: int = 768,
        time_dim: int = 128
    ):
        super().__init__()

        self.scalar_adaln = AdaLNZero(
            node_scalar_dim,
            node_vector_dim,
            smiles_dim,
            time_dim
        )

        if node_vector_dim > 0:
            from src.model.gvp import VectorLayerNorm
            self.vector_norm = VectorLayerNorm(
                node_vector_dim,
                learnable_weight=False
            )
        else:
            self.vector_norm = None


    def forward(
        self,
        node_features_tuple: Tuple[torch.Tensor, torch.Tensor],
        smiles_features: torch.Tensor,
        batch_indices: torch.Tensor,
        time_features: torch.Tensor,
        progress: Optional[float] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], dict]:

        s, V = node_features_tuple

        (s_out, V_out), gates = self.scalar_adaln(
            (s, V),
            smiles_features,
            batch_indices,
            time_features,
            progress=progress
        )

        if self.vector_norm is not None:
            V_out = self.vector_norm(V_out)

        return (s_out, V_out), gates
