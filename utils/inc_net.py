import copy
from types import SimpleNamespace

from torch import nn

from network.classifier import SimpleContinualLinear
from network.vision_transformer_adapter import vit_base_patch16_224_in21k_adapter


def get_convnet(args, pretrained=True):
    if args["convnet_type"] != "pretrained_vit_b16_224_in21k_adapter":
        raise ValueError("Expected ViT-B/16 pretrained on ImageNet-21K")
    config = SimpleNamespace(
        ffn_adapt=True,
        ffn_option="parallel",
        ffn_adapter_layernorm_option="none",
        ffn_adapter_init_option="lora",
        ffn_adapter_scalar="0.1",
        ffn_num=args["ffn_num"],
        d_model=768,
    )
    model = vit_base_patch16_224_in21k_adapter(
        pretrained=pretrained,
        num_classes=0,
        global_pool=False,
        drop_path_rate=0.0,
        tuning_config=config,
    )
    model.out_dim = 768
    return model.eval()


class SimpleVitNet(nn.Module):
    def __init__(self, args, pretrained=True):
        super().__init__()
        self.convnet = get_convnet(args, pretrained)
        self.fc = None

    @property
    def feature_dim(self):
        return self.convnet.out_dim

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        return self.requires_grad_(False).eval()

    def forward(self, x):
        return self.fc(self.extract_vector(x))

    def ca_forward(self, x):
        return self.fc(x)

    def update_fc(self, nb_classes, freeze_old=False):
        if self.fc is None:
            self.fc = self.generate_fc(self.feature_dim, nb_classes)
        else:
            self.fc.update(nb_classes, freeze_old=freeze_old)

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleContinualLinear(in_dim, out_dim)
        try:
            reference = next(self.convnet.parameters())
            fc = fc.to(device=reference.device, dtype=reference.dtype)
        except StopIteration:
            pass
        return fc

    def extract_vector(self, x):
        return self.convnet(x)
