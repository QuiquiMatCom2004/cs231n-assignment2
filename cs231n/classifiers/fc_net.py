from builtins import range
from builtins import object
import numpy as np

from ..layers import *
from ..layer_utils import *


class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: Initialize the parameters of the network, storing all values in    #
        # el diccionario self.params. Almacenar pesos y sesgos para la primera capa.
        # en W1 y b1; para la segunda capa use W2 y b2, etc. Los pesos deben ser #
        # inicializado a partir de una distribución normal centrada en 0 con estándar #
        # desviación igual a peso_escala. Los sesgos deben inicializarse a cero.   #
        #                                                                          #
        # Cuando utilice la normalización por lotes, almacene los parámetros de escala y desplazamiento para el #
        # primera capa en gamma1 y beta1; para la segunda capa use gamma2 y #
        # beta2, etc. Los parámetros de escala deben inicializarse a unos y cambiar #
        # Los parámetros deben inicializarse a ceros.                               #
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        # Cuando usamos dropout necesitamos pasar un diccionario dropout_param a cada uno
        # capa de abandono para que la capa conozca la probabilidad de abandono y el modo
        # (entrenamiento/prueba). Puede pasar el mismo dropout_param a cada capa de abandono.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # Con la normalización por lotes necesitamos realizar un seguimiento de las medias en ejecución y
        # variaciones, por lo que debemos pasar un objeto bn_param especial a cada lote
        # capa de normalización. Deberías pasar self.bn_params[0] al pase directo
        # de la primera capa de normalización por lotes, self.bn_params[1] hacia adelante
        # paso de la segunda capa de normalización del lote, etc.
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for i in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for i in range(self.num_layers - 1)]

        # Transmita todos los parámetros al tipo de datos correcto.
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Configure el modo de entrenamiento/prueba para los parámetros de norma por lotes y el parámetro de abandono, ya que
        # comportarse de manera diferente durante el entrenamiento y las pruebas.
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode
        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the fully connected net, computing  #
        # las puntuaciones de la clase para X y almacenarlas en la variable puntuaciones.          #
        #                                                                          #
        # Cuando utilices la deserción, deberás pasar self.dropout_param a cada #
        # pase hacia adelante de abandono.                                                    #
        #                                                                          #
        # Cuando utilice la normalización por lotes, deberá pasar self.bn_params[0] a #
        # el pase directo para la primera capa de normalización de lotes, pase #
        # self.bn_params[1] al paso directo para la normalización del segundo lote #
        # capa, etc.
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        # Si el modo de prueba regresa antes.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: Implement the backward pass for the fully connected net. Store the #
        # pérdida en la variable de pérdida y gradientes en el diccionario de graduados. Calcular #
        # pérdida de datos usando softmax y asegúrese de que grads[k] mantenga los gradientes #
        # para self.params[k]. ¡No olvides agregar la regularización L2!               #
        #                                                                          #
        # Cuando se utiliza la normalización por lotes/capas, no es necesario regularizar el #
        # parámetros de escala y desplazamiento.                                              #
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
