import tensorflow as tf
from src.config import CFG

def get_metrics():
    """Returns the standard metrics for binary classification in Keras 3."""
    return [
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.F1Score(name='f1_score', threshold=0.5)
    ]

def Conformer(input_shape=(256, 128, 1), num_classes=1, final_activation='sigmoid'):
    """
    Simplified Conformer Architecture for Audio Deepfake Detection.
    Matches the Kaggle training configuration.
    """
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    # 1. Convolutional Front-end (Downsampling)
    x = tf.keras.layers.Conv2D(64, kernel_size=3, strides=2, padding='same')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('gelu')(x)
    
    # 2. Reshape for Attention (Moving from 2D Spectrogram to 1D Sequence)
    # If input is (256, 128, 1) -> Conv output is (128, 64, 64)
    # We want (128, 4096) to feed into the Dense projection
    current_shape = x.shape
    # Calculate flattened dim: height (64) * channels (64) = 4096
    target_dim = current_shape[2] * current_shape[3] 
    
    x = tf.keras.layers.Reshape((-1, target_dim))(x)
    x = tf.keras.layers.Dense(144)(x) # Linear projection to model dimension
    
    # 3. Multi-Head Self-Attention Block
    # num_heads=4, key_dim=36 -> 4 * 36 = 144 (Matches the Dense output)
    mha_layer = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=36)
    attention_output = mha_layer(x, x)
    
    # Residual Connection + Layer Norm
    x = tf.keras.layers.Add()([x, attention_output]) 
    x = tf.keras.layers.LayerNormalization()(x)
    
    # 4. Global Pooling and Output Head
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation=final_activation)(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Keras3_Conformer")
    return model

def get_model(name=CFG.model_name, loss=CFG.loss):
    """Factory function to build and compile the model."""
    model = Conformer(input_shape=[*CFG.spec_shape, 1])
    
    lr = CFG.lr
    if CFG.optimizer == "Adam":
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
    elif CFG.optimizer == "AdamW":
        opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    else:
        print(f"⚠️ Optimizer {CFG.optimizer} not explicitly handled. Using Adam.")
        opt = tf.keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=get_metrics()
    )
    return model