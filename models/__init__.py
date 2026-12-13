from models.alpha import Alpha, AlphaAnalyticalWeak, AlphaLearned, AlphaLearnedSigmoid
from models.backward import Backward
from models.forward import Forward
from models.forward_rescaled import ForwardRescaled
from models.model import MLP
from models.residual import Residual

# method name -> model class; each is constructed as cls(num_layers, width), plus c= for the alpha_* methods
METHODS = {"baseline": MLP, "forward": Forward, "forward_rescaled": ForwardRescaled, "backward": Backward,
           "residual": Residual, "alpha_analytical": Alpha, "alpha_analytical_weak": AlphaAnalyticalWeak,
           "alpha_learned": AlphaLearned, "alpha_learned_sigmoid": AlphaLearnedSigmoid}
