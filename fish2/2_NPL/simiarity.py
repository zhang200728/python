import numpy as np
def cos_simiarity(x,y,eps=1e-8):
    nx=x/np.sqrt(np.sum(x**2)+eps)
    ny=y/np.sqrt(np.sum(y**2)+eps)
    return np.dot(nx,ny)
import sys
sys.path.append('..')
from create_co_matrix import create_to_matrix
from preprocess import preprocess
text='You say goodbye and I say hello.'
corpus,word_to_id,id_to_word=preprocess(text)
vocab_size=len(word_to_id)
C=create_to_matrix(corpus,vocab_size)
print(C)
c0=C[word_to_id['you']]
c1=C[word_to_id['i']]
print(cos_simiarity(c0,c1))