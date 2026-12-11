"""Step EMA implementation from the original trainer."""
import torch


class ModelEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.parameters = dict(model.named_parameters())
        self.shadow = {name: param.detach().to(dtype=torch.float32, copy=True)
                       for name, param in self.parameters.items()}

    @torch.no_grad()
    def update(self, step):
        decay = min(self.decay, (1 + step) / (10 + step))
        weights = [param.detach().float() for param in self.parameters.values()]
        torch._foreach_lerp_(list(self.shadow.values()), weights, 1 - decay)

    @torch.no_grad()
    def load_state_dict(self, state):
        for name, value in self.shadow.items():
            value.copy_(state[name])
