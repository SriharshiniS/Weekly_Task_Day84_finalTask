import tensorflow as tf

def build_model(num_users, num_items, embedding_dim=16):
    user_input = tf.keras.layers.Input(shape=(1,))
    item_input = tf.keras.layers.Input(shape=(1,))

    user_emb = tf.keras.layers.Embedding(num_users, embedding_dim)(user_input)
    item_emb = tf.keras.layers.Embedding(num_items, embedding_dim)(item_input)

    x = tf.keras.layers.Concatenate()([
        tf.keras.layers.Flatten()(user_emb),
        tf.keras.layers.Flatten()(item_emb)
    ])

    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)

    output = tf.keras.layers.Dense(1, activation='sigmoid')(x)

    model = tf.keras.Model([user_input, item_input], output)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    return model