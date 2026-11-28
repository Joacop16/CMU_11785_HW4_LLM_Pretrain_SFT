import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        # Initialize your softmax layer
        # What dimension should you pass to the softmax constructor?
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = NotImplementedError
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E) where L is target sequence length
        :param K: Key matrix of shape (N, ..., H, S, E) where S is source sequence length
        :param V: Value matrix of shape (N, ..., H, S, Ev) where Ev is value dimension
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where 1/True indicates a position to ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        self.Q, self.K, self.V = Q, K, V
        self.d_k = Q.shape[-1]
        
        # Calculate attention scores
        scaled_dot_product = Q @ np.swapaxes(K, -1, -2) / np.sqrt(self.d_k)

        # Apply mask BEFORE softmax so valid positions renormalize correctly
        if mask is not None:
            scaled_dot_product = np.where(mask, -self.eps, scaled_dot_product)

        # Softmax over the source axis (last)
        self.softmax = Softmax(dim=-1)
        attention_scores = self.softmax.forward(scaled_dot_product)

        # Fully masked rows would be uniform here; force masked positions to 0
        if mask is not None:
            attention_scores = np.where(mask, 0.0, attention_scores)

        self.attention_scores = attention_scores
        self.mask = mask

        output = self.attention_scores @ V
        return output
    
    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        d_V = np.swapaxes(self.attention_scores, -1, -2) @ d_output
        
        d_attention_scores = d_output @ np.swapaxes(self.V, -1, -2)
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)

        # Masked positions (incl. fully masked rows) get no gradient
        if self.mask is not None:
            d_scaled_dot_product = np.where(self.mask, 0.0, d_scaled_dot_product)
        
        d_scaled_dot_product = d_scaled_dot_product / np.sqrt(self.d_k)
        
        d_Q = d_scaled_dot_product @ self.K
        d_K = np.swapaxes(d_scaled_dot_product, -1, -2) @ self.Q
        
        return d_Q, d_K, d_V

