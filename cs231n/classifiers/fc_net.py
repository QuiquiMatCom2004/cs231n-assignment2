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
        dims = [input_dim] + hidden_dims + [num_classes]
        for i in range(self.num_layers):
            self.params[f'W{i+1}'] = np.random.randn(dims[i], dims[i+1]) * weight_scale
            self.params[f'b{i+1}'] = np.zeros(dims[i+1])
            if normalization in ('batchnorm', 'layernorm') and i < self.num_layers - 1:
                self.params[f'gamma{i+1}'] = np.ones(dims[i+1])
                self.params[f'beta{i+1}']  = np.zeros(dims[i+1])
        ############################################################################
        #                             END OF YOUR CODE                             #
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
        # TODO: Implement the forward pass for the fully connected net.            #
        ############################################################################
        caches = []
        out = X

        for i in range(self.num_layers - 1):
            W = self.params[f'W{i+1}']
            b = self.params[f'b{i+1}']

            out, fc_cache = affine_forward(out, W, b)

            bn_cache = None
            if self.normalization == 'batchnorm':
                gamma = self.params[f'gamma{i+1}']
                beta  = self.params[f'beta{i+1}']
                out, bn_cache = batchnorm_forward(out, gamma, beta, self.bn_params[i])
            elif self.normalization == 'layernorm':
                gamma = self.params[f'gamma{i+1}']
                beta  = self.params[f'beta{i+1}']
                out, bn_cache = layernorm_forward(out, gamma, beta, self.bn_params[i])

            out, relu_cache = relu_forward(out)

            drop_cache = None
            if self.use_dropout:
                out, drop_cache = dropout_forward(out, self.dropout_param)

            caches.append((fc_cache, bn_cache, relu_cache, drop_cache))

        W = self.params[f'W{self.num_layers}']
        b = self.params[f'b{self.num_layers}']
        scores, last_cache = affine_forward(out, W, b)
        caches.append((last_cache, None, None, None))
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # Si el modo de prueba regresa antes.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: Implement the backward pass for the fully connected net.           #
        ############################################################################
        loss, dout = softmax_loss(scores, y)

        for i in range(self.num_layers):
            loss += 0.5 * self.reg * np.sum(self.params[f'W{i+1}'] ** 2)

        fc_cache, _, _, _ = caches[self.num_layers - 1]
        dout, dw, db = affine_backward(dout, fc_cache)
        grads[f'W{self.num_layers}'] = dw + self.reg * self.params[f'W{self.num_layers}']
        grads[f'b{self.num_layers}'] = db

        for i in range(self.num_layers - 2, -1, -1):
            fc_cache, bn_cache, relu_cache, drop_cache = caches[i]

            if self.use_dropout:
                dout = dropout_backward(dout, drop_cache)

            dout = relu_backward(dout, relu_cache)

            if self.normalization == 'batchnorm':
                dout, dgamma, dbeta = batchnorm_backward(dout, bn_cache)
                grads[f'gamma{i+1}'] = dgamma
                grads[f'beta{i+1}']  = dbeta
            elif self.normalization == 'layernorm':
                dout, dgamma, dbeta = layernorm_backward(dout, bn_cache)
                grads[f'gamma{i+1}'] = dgamma
                grads[f'beta{i+1}']  = dbeta

            dout, dw, db = affine_backward(dout, fc_cache)
            grads[f'W{i+1}'] = dw + self.reg * self.params[f'W{i+1}']
            grads[f'b{i+1}'] = db
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads
