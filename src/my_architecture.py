from src.config import CFG 
import tensorflow as tf

def get_metrics():
    # Native Keras 3 metrics (No TFA needed)
    acc = tf.keras.metrics.BinaryAccuracy(name='accuracy')
    
    # In Keras 3, F1Score is built-in!
    f1_score = tf.keras.metrics.F1Score(
        average='macro', 
        threshold=0.5, 
        name='f1_score'
    )
    
    precision = tf.keras.metrics.Precision(name='precision')
    recall = tf.keras.metrics.Recall(name='recall')
    auc = tf.keras.metrics.AUC(name='auc')
    
    return [acc, f1_score, precision, recall, auc]

def get_model(name=CFG.model_name, loss=CFG.loss):
    model = Conformer(input_shape=[*CFG.spec_shape, 1], pretrain=True)
    lr = CFG.lr
    
    # 2026 Modern Optimizer Logic
    if CFG.optimizer == "Adam":
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
        
    elif CFG.optimizer == "AdamW":
        # AdamW is now built directly into Keras
        opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
        
    elif CFG.optimizer == "RectifiedAdam":
        # Fallback: RAdam is no longer in TFA/Keras 3. 
        # We use Adam with a slight warm-up or standard Adam.
        print("⚠️ RectifiedAdam not found in 2026 environment. Falling back to Adam.")
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
        
    else:
        raise ValueError(f"Wrong Optimizer Name: {CFG.optimizer}")

    model.compile(
        optimizer=opt,
        loss=loss,
        # steps_per_execution helps speed up training on Kaggle GPUs/TPUs
        steps_per_execution=CFG.steps_per_execution, 
        metrics=get_metrics()
    )
    return model


def Conformer(input_shape=(256, 128, 1), num_classes=1, final_activation='sigmoid', pretrain=False):
    # 1. Define Input
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    # 2. Convolutional Feature Extraction
    x = tf.keras.layers.Conv2D(64, kernel_size=3, strides=2, padding='same')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('gelu')(x)
    
    # --- FIXED SECTION: Reshape and Project ---
    # We calculate the target shape explicitly to avoid 'None' errors
    # If input is (256, 128, 1) -> after Conv(strides=2) it is (128, 64, 64)
    # We want to flatten the 'height' (64) into the 'channels' (64)
    target_dim = x.shape[-1] * x.shape[-2] 
    
    reshape_layer = tf.keras.layers.Reshape((-1, target_dim))
    x = reshape_layer(x) # Call the object on the tensor
    
    dense_proj = tf.keras.layers.Dense(144)
    x = dense_proj(x) 
    # ------------------------------------------

    # 3. Modern Multi-Head Attention
    # num_heads * key_dim must equal the input dimension (144) for easy residual adds
    mha_layer = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=36)
    attention_output = mha_layer(x, x)
    
    x = tf.keras.layers.Add()([x, attention_output]) 
    x = tf.keras.layers.LayerNormalization()(x)
    
    # 4. Global Pooling and Output
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    
    final_dense = tf.keras.layers.Dense(num_classes, activation=final_activation)
    outputs = final_dense(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Keras3_Conformer")
    
    return model