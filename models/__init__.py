from models.alpha import Alpha, AlphaLearned
from models.backward import Backward
from models.forward import Forward
from models.forward_rescaled import ForwardRescaled
from models.model import MLP
from models.residual import Residual

# method name -> model class; each is constructed as cls(num_layers, width), plus c= for the alpha methods
METHODS = {"baseline": MLP, "forward": Forward, "forward_rescaled": ForwardRescaled, "backward": Backward,
           "residual": Residual, "alpha": Alpha, "alpha_learned": AlphaLearned}
