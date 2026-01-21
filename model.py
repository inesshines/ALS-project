import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate, Attention
from tensorflow.keras.models import Model

def build_model(audio_dim, emg_dim):

    audio_input = Input(shape=(audio_dim,))
    a = Dense(64, activation="relu")(audio_input)
    a = Dense(64, activation="relu")(a)
    a_att = Attention()([a[:, None, :], a[:, None, :]])
    a_att = tf.squeeze(a_att, axis=1)

    emg_input = Input(shape=(emg_dim,))
    e = Dense(32, activation="relu")(emg_input)

    fusion = Concatenate()([a_att, e])
    fusion = Dense(64, activation="relu")(fusion)

    output = Dense(1, activation="sigmoid")(fusion)

    model = Model([audio_input, emg_input], output)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    return model
