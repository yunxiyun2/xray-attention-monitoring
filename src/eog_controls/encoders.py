"""Same-supervision controls. No time indices enter the pointwise encoder."""
import math

import torch
from torch import nn

from eog_si_mset.model import GradientReversal, SIMSET


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ControlEncoder(nn.Module):
    def __init__(self, n_subjects, kind, width=96, hidden=512, dropout=.2,
                 mean=None, scale=None):
        super().__init__()
        if kind not in ('six_mlp', 'pointwise'):
            raise ValueError('Unknown control encoder')
        self.kind = kind
        input_width = 6 if kind == 'six_mlp' else 3
        self.phi = nn.Sequential(nn.Linear(input_width, width), nn.LayerNorm(width), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, width), nn.LayerNorm(width))
        self.binary_head = nn.Linear(width, 1)
        self.kss_head = nn.Linear(width, 1)
        self.subject_head = nn.Linear(width, n_subjects)
        self.register_buffer('feature_mean', torch.as_tensor(mean if mean is not None else [0.]*6, dtype=torch.float32))
        self.register_buffer('feature_scale', torch.as_tensor(scale if scale is not None else [1.]*6, dtype=torch.float32))

    def forward(self, values, reversal_weight=0.):
        if self.kind == 'six_mlp':
            embedding = self.phi((values-self.feature_mean)/self.feature_scale)
        else:
            # Shared pointwise mapping and symmetric pooling: permutation invariant.
            # The third channel still encodes velocity computed during preprocessing.
            embedding = self.phi(values.transpose(1, 2)).mean(dim=1)
        embedding = self.rho(embedding)
        return {'binary_logit': self.binary_head(embedding).squeeze(-1),
                'kss': torch.sigmoid(self.kss_head(embedding).squeeze(-1)),
                'embedding': embedding,
                'subject_logits': self.subject_head(GradientReversal.apply(embedding, reversal_weight))}


def matched_control(n_subjects, kind, model_config, mean=None, scale=None):
    """Set rho width algebraically, never by held-out performance."""
    reference = SIMSET(n_subjects=n_subjects, **model_config)
    target = parameter_count(reference)
    width = model_config['d_model']
    probe = ControlEncoder(n_subjects, kind, width, 1, model_config['dropout'])
    per_hidden = 2*width+1
    hidden = max(1, int(round((target-parameter_count(probe))/per_hidden))+1)
    model = ControlEncoder(n_subjects, kind, width, hidden, model_config['dropout'], mean, scale)
    ratio = parameter_count(model)/target
    if not math.isfinite(ratio) or not .9 <= ratio <= 1.1:
        raise ValueError(f'Control parameter budget outside 10%: {ratio}')
    return model
