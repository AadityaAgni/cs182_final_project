from models.backward import Backward
from models.forward import Forward
from models.forward_rescaled import ForwardRescaled
from models.model import MLP
from models.residual import Residual

# method name -> model class; each is constructed as cls(num_layers, width)
METHODS = {"baseline": MLP, "forward": Forward, "forward_rescaled": ForwardRescaled, "backward": Backward,
           "residual": Residual}
