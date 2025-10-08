import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def multiplicative_attention(decoder_hidden_state, encoder_hidden_states, W_mult):
    """
    decoder_hidden_state: np.array of shape (n_features_dec, 1)
    encoder_hidden_states: np.array of shape (n_features_enc, n_states)
    W_mult: np.array of shape (n_features_dec, n_features_enc)

    return: np.array of shape (n_features_enc, 1)
        Final attention vector
    """
    n_states = encoder_hidden_states.shape[1]
    scores = np.zeros(n_states)
    
    # Преобразуем decoder state в плоский вектор для матричного умножения
    decoder_state_flat = decoder_hidden_state.flatten()
    
    # Вычисляем scores для каждого состояния энкодера
    for i in range(n_states):
        h_i = encoder_hidden_states[:, i]  
        e_i = decoder_state_flat @ W_mult @ h_i
        scores[i] = e_i

    # Применяем softmax для получения весов внимания
    attention_weights = softmax(scores)
    
    # Вычисляем контекстный вектор как взвешенную сумму состояний энкодера
    attention_vector = encoder_hidden_states @ attention_weights.reshape(-1, 1)
    
    return attention_vector


def additive_attention(decoder_hidden_state, encoder_hidden_states, v_add, W_add_enc, W_add_dec):
    """
    decoder_hidden_state: np.array of shape (n_features_dec, 1)
    encoder_hidden_states: np.array of shape (n_features_enc, n_states)
    v_add: np.array of shape (n_features_int, 1)
    W_add_enc: np.array of shape (n_features_int, n_features_enc)
    W_add_dec: np.array of shape (n_features_int, n_features_dec)

    return: np.array of shape (n_features_enc, 1)
        Final attention vector
    """
    n_states = encoder_hidden_states.shape[1]
    scores = np.zeros(n_states)
    
    # Вычисляем W_dec * s один раз для всех состояний
    W_dec_s = W_add_dec @ decoder_hidden_state 
    
    # Вычисляем scores для каждого состояния энкодера
    for i in range(n_states):
        h_i = encoder_hidden_states[:, i:i+1]  # берем i-ое состояние как вектор-столбец
        intermediate = W_add_enc @ h_i + W_dec_s 
        tanh_result = np.tanh(intermediate) 
        e_i = v_add.T @ tanh_result 
        scores[i] = e_i[0, 0]
        
    # Применяем softmax для получения весов внимания
    attention_weights = softmax(scores)
    
    # Вычисляем контекстный вектор как взвешенную сумму состояний энкодера
    attention_vector = encoder_hidden_states @ attention_weights.reshape(-1, 1)
    
    return attention_vector