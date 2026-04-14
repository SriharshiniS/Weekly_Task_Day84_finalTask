import tensorflow as tf

def build_lstm(num_items):
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(num_items, 16),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(num_items, activation='softmax')
    ])

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
    return model