import sys
import numpy as np
sys.path.append('..')
from create_co_matrix import create_to_matrix
from preprocess import preprocess
from simiarity import cos_simiarity
def most_similar(query,word_to_id,id_to_word,word_matrix,top=5):
    if query not in word_to_id:
        print('%s is not found' % query)
        return
    print ('\n[query]'+query)
    query_id=word_to_id[query]
    query_vec=word_matrix[query_id]
    vocab_size=len(id_to_word)
    simiarity=np.zeros(vocab_size)
    for i in range(vocab_size):
        simiarity[i] = cos_simiarity(word_matrix[i],query_vec)
    count=0
    for i in (-1*simiarity).argsort():
        if id_to_word[i]==query:
            continue
        print('%s:%s' % (id_to_word[i],simiarity[i]))

        count += 1
        if count>=top:
            return
text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocab_size = len(word_to_id)
C = create_to_matrix(corpus, vocab_size)
most_similar('you', word_to_id, id_to_word, C, top=5)