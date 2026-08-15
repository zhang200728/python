import sys
sys.path.append('..')
import numpy as np
from T_Affine import TimeAffine
from T_Emdding import TimeEmbedding
from TimeRNN import TimeRNN
class SimpleRNlm:
    def __init__(self,vocab_size,wordvec_size,hidden_size):
        V,D,H=vocab_size,wordvec_size,hidden_size
        rn=np.random.randn
        embed_W=(rn(V,D)/100).astype('f')
        rnn_Wx=(rn(D,H)/np.sqrt(D)).astype('f')
        rnn_Wh=(rn(H,H)/np.sqrt(H)).astype('f')
        rnn_b=np.zeros(H).astype('f')
        affine_W=(rn(H,V)/np.sqrt(H)).astype('f')
        affine_b=np.zeros(V).astype('f')
        #生成层
        self.layers=[
            TimeEmbedding(embed_W),
            TimeRNN(rnn_Wx,rnn_Wh,stateful=True),
            TimeAffine(affine_W,affine_b)
        ]
        