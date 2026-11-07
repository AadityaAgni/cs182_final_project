import torch
import torch.nn as nn

DATASET_CONFIGS = {
    'CIFAR10': {'in_dim': 3*32*32, 'width': 512, 'num_classes': 10}, # https://www.kaggle.com/code/yorkyong/exploring-cifar-10-w-mlp-cnn-resnet#4-%7C-IMPLEMENTING-A-MULTI-LAYER-PERCEPTRON-FOR-CIFAR-10-CLASSIFICATION 
}

class MLP(nn.Module):
     def __init__(self, num_layers: int, dataset: str, init: str = "kaiming", width: int | None = None):
        
        super().__init__()
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(DATASET_CONFIGS)}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
 
        cfg = DATASET_CONFIGS[dataset]
        self.dataset = dataset
        self.num_layers = num_layers
        self.width = width if width is not None else cfg["width"]  # optional override
        self.activations: list[torch.Tensor] = []
 
        dims = [cfg["in_dim"]] + [self.width] * num_layers
        self.hidden = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(self.width, cfg["num_classes"])
        self.act = nn.ReLU()
        self._init_weights(init)
 
    def _init_weights(self, init: str):
        if init == "default":
            return
        for layer in [*self.hidden, self.readout]:
            if init == "kaiming":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            elif init == "orthogonal":
                nn.init.orthogonal_(layer.weight, gain=nn.init.calculate_gain("relu"))
            else:
                raise ValueError(f"Unknown init {init!r}")
            nn.init.zeros_(layer.bias)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for layer in self.hidden:
            a = layer(x)  # pre-activation a^(l)
            if self.track_activations and a.requires_grad:
                a.retain_grad()
                self.activations.append(a)
            x = self.act(a)
        return self.readout(x)