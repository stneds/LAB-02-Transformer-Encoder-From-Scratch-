import numpy as np
import pandas as pd
import random

np.random.seed(42)
#Tratamento de dados

def criar_vocabulario(frase):
    palavras_unicas = list(set(frase))
    ids = random.sample(range(100), len(palavras_unicas))
    vocab = dict(zip(palavras_unicas, ids))

    df_vocab = pd.DataFrame(vocab.items(), columns=["palavra", "id"])

    return vocab, palavras_unicas, df_vocab


def frase_para_ids(frase, vocab):
    return [vocab[p] for p in frase]


def criar_embeddings(vocab_size, d_model=64):
    return np.random.randn(vocab_size, d_model)


def criar_tensor_entrada(frase, palavras_unicas, embedding_table):
    X = embedding_table[[palavras_unicas.index(p) for p in frase]]
    X = X[np.newaxis, :, :]
    return X


#Funções Matemáticas

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def self_attention(X):

    d_model = X.shape[-1]

    WQ = np.random.randn(d_model, d_model)
    WK = np.random.randn(d_model, d_model)
    WV = np.random.randn(d_model, d_model)

    Q = X @ WQ
    K = X @ WK
    V = X @ WV

    scores = Q @ K.transpose(0, 2, 1)

    dk = K.shape[-1]

    scores = scores / np.sqrt(dk)

    attention_weights = softmax(scores)

    output = attention_weights @ V

    return output

def layer_norm(X, eps=1e-6):

    mean = np.mean(X, axis=-1, keepdims=True)

    var = np.var(X, axis=-1, keepdims=True)

    X_norm = (X - mean) / np.sqrt(var + eps)

    return X_norm

def feed_forward(X):

    d_model = X.shape[-1]

    d_ff = 256

    W1 = np.random.randn(d_model, d_ff)
    b1 = np.random.randn(d_ff)

    W2 = np.random.randn(d_ff, d_model)
    b2 = np.random.randn(d_model)

    hidden = X @ W1 + b1

    relu = np.maximum(0, hidden)

    output = relu @ W2 + b2

    return output

#ENCODER

def encoder_layer(X):

    X_att = self_attention(X)

    X_norm1 = layer_norm(X + X_att)

    X_ffn = feed_forward(X_norm1)

    X_out = layer_norm(X_norm1 + X_ffn)

    return X_out

#MAIN

def main():

    frase = input("Digite uma frase: ").lower().split()

    vocab, palavras_unicas, df_vocab = criar_vocabulario(frase)

    print("\n VOCABULÁRIO ")
    print(df_vocab)

    ids_frase = frase_para_ids(frase, vocab)

    print("\n FRASE EM IDs ")
    print(ids_frase)

    d_model = 64
    embedding_table = criar_embeddings(len(vocab), d_model)

    X = criar_tensor_entrada(frase, palavras_unicas, embedding_table)

    N = 6

    for i in range(N):
        X = encoder_layer(X)

    print("\n SHAPE DO TENSOR ")
    print(X.shape)
    print("\n SAÍDA FINAL DO ENCODER ")
    print(X.shape)

if __name__ == "__main__":
    main()