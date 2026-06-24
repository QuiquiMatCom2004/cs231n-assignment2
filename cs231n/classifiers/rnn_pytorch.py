import numpy as np
import torch
from ..rnn_layers_pytorch import *


class CaptioningRNN:
    """
    A CaptioningRNN produces captions from image features using a recurrent
    neural network.

    The RNN receives input vectors of size D, has a vocab size of V, works on
    sequences of length T, has an RNN hidden dimension of H, uses word vectors
    of dimension W, and operates on minibatches of size N.

    Note that we don't use any regularization for the CaptioningRNN.
    """

    def __init__(
        self,
        word_to_idx,
        input_dim=512,
        wordvec_dim=128,
        hidden_dim=128,
        cell_type="rnn",
        dtype=torch.float32,
    ):
        """
        Construct a new CaptioningRNN instance.

        Inputs:
        - word_to_idx: A dictionary giving the vocabulary. It contains V entries,
          and maps each string to a unique integer in the range [0, V).
        - input_dim: Dimension D of input image feature vectors.
        - wordvec_dim: Dimension W of word vectors.
        - hidden_dim: Dimension H for the hidden state of the RNN.
        - cell_type: What type of RNN to use; either 'rnn' or 'lstm'.
        - dtype: numpy datatype to use; use float32 for training and float64 for
          numeric gradient checking.
        """
        if cell_type not in {"rnn", "lstm"}:
            raise ValueError('Invalid cell_type "%s"' % cell_type)

        self.cell_type = cell_type
        self.dtype = dtype
        self.word_to_idx = word_to_idx
        self.idx_to_word = {i: w for w, i in word_to_idx.items()}
        self.params = {}

        vocab_size = len(word_to_idx)

        self._null = word_to_idx["<NULL>"]
        self._start = word_to_idx.get("<START>", None)
        self._end = word_to_idx.get("<END>", None)

        # Inicializar vectores de palabras
        self.params["W_embed"] = torch.randn(vocab_size, wordvec_dim)
        self.params["W_embed"] /= 100

        # Inicializar CNN -> parámetros de proyección de estado oculto
        self.params["W_proj"] = torch.randn(input_dim, hidden_dim)
        self.params["W_proj"] /= np.sqrt(input_dim)
        self.params["b_proj"] = torch.zeros(hidden_dim)

        # Inicializar parámetros para el RNN
        dim_mul = {"lstm": 4, "rnn": 1}[cell_type]
        self.params["Wx"] = torch.randn(wordvec_dim, dim_mul * hidden_dim)
        self.params["Wx"] /= np.sqrt(wordvec_dim)
        self.params["Wh"] = torch.randn(hidden_dim, dim_mul * hidden_dim)
        self.params["Wh"] /= np.sqrt(hidden_dim)
        self.params["b"] = torch.zeros(dim_mul * hidden_dim)

        # Inicializar la salida a los pesos de vocabulario
        self.params["W_vocab"] = torch.randn(hidden_dim, vocab_size)
        self.params["W_vocab"] /= np.sqrt(hidden_dim)
        self.params["b_vocab"] = torch.zeros(vocab_size)

        # Parámetros de conversión para corregir el tipo de letra
        for k, v in self.params.items():
            self.params[k] = v.to(self.dtype)

    def loss(self, features, captions):
        """
        Compute training-time loss for the RNN. We input image features and
        ground-truth captions for those images, and use an RNN (or LSTM) to compute
        loss and gradients on all parameters.

        Inputs:
        - features: Input image features, of shape (N, D)
        - captions: Ground-truth captions; an integer array of shape (N, T + 1) where
          each element is in the range 0 <= y[i, t] < V

        Returns a tuple of:
        - loss: Scalar loss
        """
        # Corta los subtítulos en dos partes: captions_in tiene todo menos la última palabra
        # y será ingresado al RNN; captions_out tiene todo menos el primero
        # palabra y esto es lo que esperaremos que genere el RNN. Estos están compensados
        # uno en relación con el otro porque el RNN debería producir la palabra (t+1)
        # después de recibir la palabra t. El primer elemento de captions_in será el INICIO
        # token, y el primer elemento de captions_out será la primera palabra.
        captions_in = captions[:, :-1]
        captions_out = captions[:, 1:]

        # Necesitarás esto
        mask = captions_out != self._null

        # Peso y sesgo para la transformación afín desde las características de la imagen hasta la inicial
        # estado oculto
        W_proj, b_proj = self.params["W_proj"], self.params["b_proj"]

        # Matriz de incrustación de palabras
        W_embed = self.params["W_embed"]

        # Entrada a oculta, oculta a oculta y sesgos para el RNN
        Wx, Wh, b = self.params["Wx"], self.params["Wh"], self.params["b"]

        # Peso y sesgo para la transformación de vocabulario oculto a vocabulario.
        W_vocab, b_vocab = self.params["W_vocab"], self.params["b_vocab"]

        loss = 0.0
        ############################################################################
        # TODO: Implement the forward pass for the CaptioningRNN.                  #
        # En el pase hacia adelante deberás hacer lo siguiente: #
        # (1) Utilice una transformación afín para calcular el estado oculto inicial
        #     de las características de la imagen. Esto debería producir una matriz de forma (N, H)#
        # (2) Utilice una capa de incrustación de palabras para transformar las palabras en captions_in #
        #     desde índices hasta vectores, dando una matriz de forma (N, T, W).         #
        # (3) Utilice un RNN básico o un LSTM (según self.cell_type) para #
        #     procesar la secuencia de vectores de palabras de entrada y producir un estado oculto #
        #     vectores para todos los pasos de tiempo, produciendo una matriz de formas (N, T, H).    #
        # (4) Utilice una transformación afín (temporal) para calcular puntuaciones sobre el #
        #     vocabulario en cada paso usando los estados ocultos, dando un #
        #     conjunto de formas (N, T, V).                                            #
        # (5) Utilice softmax (temporal) para calcular la pérdida utilizando captions_out, ignorando #
        #     los puntos donde la palabra de salida es <NULL> usando la máscara de arriba.     #
        #                                                                          #
        # ¡No te preocupes por regularizar los pesos o sus gradientes!          #
        #                                                                          #
        # Tampoco es necesario implementar el pase hacia atrás.                      #
        ############################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################

        return loss

    def sample(self, features, max_length=30):
        """
        Run a test-time forward pass for the model, sampling captions for input
        feature vectors.

        At each timestep, we embed the current word, pass it and the previous hidden
        state to the RNN to get the next hidden state, use the hidden state to get
        scores for all vocab words, and choose the word with the highest score as
        the next word. The initial hidden state is computed by applying an affine
        transform to the input image features, and the initial word is the <START>
        token.

        For LSTMs you will also have to keep track of the cell state; in that case
        the initial cell state should be zero.

        Inputs:
        - features: Array of input image features of shape (N, D).
        - max_length: Maximum length T of generated captions.

        Returns:
        - captions: Array of shape (N, max_length) giving sampled captions,
          where each element is an integer in the range [0, V). The first element
          of captions should be the first sampled word, not the <START> token.
        """
        N = features.shape[0]
        captions = self._null * torch.ones((N, max_length), dtype=torch.long)

        # Desempaquetar parámetros
        W_proj, b_proj = self.params["W_proj"], self.params["b_proj"]
        W_embed = self.params["W_embed"]
        Wx, Wh, b = self.params["Wx"], self.params["Wh"], self.params["b"]
        W_vocab, b_vocab = self.params["W_vocab"], self.params["b_vocab"]

        ###########################################################################
        # TODO: Implement test-time sampling for the model. You will need to      #
        # inicialice el estado oculto del RNN aplicando el afín aprendido #
        # transformar a las características de la imagen de entrada. La primera palabra que le das a #
        # el RNN debe ser el token <START>; su valor se almacena en el #
        # variable self._start. En cada paso deberás hacer lo siguiente: #
        # (1) Incrustar la palabra anterior utilizando las incrustaciones de palabras aprendidas #
        # (2) Realice un paso RNN utilizando el estado oculto anterior y el # incrustado
        #     palabra actual para obtener el siguiente estado oculto.                          #
        # (3) Aplique la transformación afín aprendida al siguiente estado oculto a #
        #     obtener puntuaciones para todas las palabras del vocabulario #
        # (4) Seleccione la palabra con mayor puntuación como siguiente palabra, escribiéndola #
        #     (la palabra índice) al espacio apropiado en la variable de títulos #
        #                                                                         #
        # Para simplificar, no es necesario dejar de generar después de un token <END> #
        # Se muestra, pero puedes hacerlo si lo deseas.                                 #
        #                                                                         #
        # SUGERENCIA: No podrá utilizar rnn_forward o lstm_forward #
        # funciones; deberás llamar a rnn_step_forward o lstm_step_forward en #
        # un bucle.                                                                 #
        #                                                                         #
        # NOTE: we are still working over minibatches in this function. Also if   #
        # Si está utilizando un LSTM, inicialice el estado de la primera celda en ceros.        #
        ###########################################################################
        # 
        ############################################################################
        #                             FIN DE TU CÓDIGO #
        ############################################################################
        return captions
