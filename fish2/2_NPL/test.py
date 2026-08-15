import sys
sys.path.append('..')
import numpy as np
from create_co_matrix import create_to_matrix
from preprocess import preprocess
from simiarity import cos_simiarity
from ppmi import ppmi
text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(word_to_id)
C = create_to_matrix(corpus, vocab_size)
W = ppmi(C)
np.set_printoptions(precision=3) # 有效位数为3位
print('covariance matrix')
print(C)
print('-'*50)
print('PPMI')
print(W)