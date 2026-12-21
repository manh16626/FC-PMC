import logging

from torch import nn

logger = logging.getLogger(__name__)


def log_count_parameter(param_groups):
    all_params = []
    for g in param_groups:
        all_params += list(g["params"])

    all_count = sum(p.numel() for p in all_params)
    trainable_count = sum(p.numel() for p in all_params if p.requires_grad)

    logger.info(f"All params: {all_count}")
    logger.info(f"Trainable params: {trainable_count}")


def tensor2numpy(x):
    return x.detach().cpu().numpy()


class BaseAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        encoded_x = self.encoder(x)
        reconstructed_x = self.decoder(encoded_x)
        return reconstructed_x + x


class AutoencoderSigmoid(BaseAttention):
    def __init__(self, input_dims=768, code_dims=384):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dims, 64), nn.GELU(), nn.Linear(64, code_dims), nn.GELU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dims, 64), nn.GELU(), nn.Linear(64, input_dims), nn.Sigmoid()
        )
