from builtins import object
import numpy as np

from ..layers import *
from ..fast_layers import *
from ..layer_utils import *


class ThreeLayerConvNet(object):
    """
    A three-layer convolutional network with the following architecture:

    conv - relu - 2x2 max pool - affine - relu - affine - softmax

    The network operates on minibatches of data that have shape (N, C, H, W)
    consisting of N images, each with height H and width W and with C input
    channels.
    """

    def __init__(
        self,
        input_dim=(3, 32, 32),
        num_filters=32,
        filter_size=7,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
        dtype=np.float32,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: Tuple (C, H, W) giving size of input data
        - num_filters: Number of filters to use in the convolutional layer
        - filter_size: Width/height of filters to use in the convolutional layer
        - hidden_dim: Number of units to use in the fully-connected hidden layer
        - num_classes: Number of scores to produce from the final affine layer.
        - weight_scale: Scalar giving standard deviation for random initialization
          of weights.
        - reg: Scalar giving L2 regularization strength
        - dtype: numpy datatype to use for computation.
        """
        self.params = {}
        self.reg = reg
        self.dtype = dtype

        ############################################################################
        # TODO: Initialize weights and biases for the three-layer convolutional    #
        # red. Los pesos deben inicializarse desde un gaussiano centrado en 0,0 #
        # con desviación estándar igual a peso_escala; los sesgos deben ser #
        # inicializado a cero. Todos los pesos y sesgos deben almacenarse en el #
        #  diccionario self.params. Almacenar pesos y sesgos para el convolucional #
        # capa usando las teclas 'W1' y 'b1'; use las teclas 'W2' y 'b2' para #
        # pesos y sesgos de la capa afín oculta y claves 'W3' y 'b3' #
        # para los pesos y sesgos de la capa afín de salida.                   #
        #                                                                          #
        # IMPORTANTE: Para esta tarea, puedes asumir que el relleno #
        # y el paso de la primera capa convolucional se eligen de modo que #
        # **el ancho y el alto de la entrada se conservan**. Echa un vistazo a #
        # el inicio de la función loss() para ver cómo sucede eso.                #
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """
        Evaluate loss and gradient for the three-layer convolutional network.

        Input / output: Same API as TwoLayerNet in fc_net.py.
        """
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]
        W3, b3 = self.params["W3"], self.params["b3"]

        # pase conv_param al pase directo para la capa convolucional
        # Relleno y zancada elegidos para preservar el tamaño espacial de entrada
        filter_size = W1.shape[2]
        conv_param = {"stride": 1, "pad": (filter_size - 1) // 2}

        # pase pool_param al pase directo para la capa de agrupación máxima
        pool_param = {"pool_height": 2, "pool_width": 2, "stride": 2}

        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the three-layer convolutional net,  #
        # calcular las puntuaciones de clase para X y almacenarlas en las puntuaciones #
        # variable.                                                                #
        #                                                                          #
        # Recuerda que puedes usar las funciones definidas en cs231n/fast_layers.py y #
        # cs231n/layer_utils.py en su implementación (ya importado).         #
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        if y is None:
            return scores

        loss, grads = 0, {}
        ############################################################################
        # TODO: Implement the backward pass for the three-layer convolutional net, #
        # almacenar la pérdida y los gradientes en las variables de pérdida y graduación. Calcular #
        # pérdida de datos usando softmax y asegúrese de que grads[k] mantenga los gradientes #
        # para self.params[k]. ¡No olvides agregar la regularización L2!               #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # pruebas automatizadas, asegúrese de que su regularización L2 incluya un factor #
        # de 0,5 para simplificar la expresión del gradiente.                      #
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        return loss, grads
