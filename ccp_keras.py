"""CCP candidates in TensorFlow/Keras (Sequential API): ANN (fastText-style), CNN, BiLSTM.
 --mode train : train on in-scope data, save model + logits + curves  (GPU allowed)
 --mode bench : CPU-only latency / memory benchmark of the saved model"""
import argparse, json, os, resource, sys, time, numpy as np

def build(name, vec, K, emb=128):
    from keras import layers, Sequential
    V = vec.vocabulary_size()
    core = {"ann": [layers.Embedding(V, emb, mask_zero=True), layers.GlobalAveragePooling1D(), layers.Dense(256, activation="relu"), layers.Dropout(0.3)],
            "cnn": [layers.Embedding(V, emb), layers.Conv1D(128, 3, activation="relu"), layers.GlobalMaxPooling1D(), layers.Dropout(0.3)],
            "bilstm": [layers.Embedding(V, emb, mask_zero=True), layers.Bidirectional(layers.LSTM(128, return_sequences=True)), layers.GlobalMaxPooling1D(), layers.Dropout(0.3)]}[name]
    return Sequential([layers.Input(shape=(1,), dtype="string"), vec] + core + [layers.Dense(K)], name=name)  # K logits (softmax is applied in the loss / scores)

def train(a):
    import tensorflow as tf, keras
    from keras import layers
    from common import read_split
    tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(a.threads)
    (trx, trl), (vax, val), (tex, tel) = [read_split(f"{a.data_dir}/{s}.csv") for s in ["train", "val", "test"]]
    labels = sorted(set(trl)); l2i = {l: i for i, l in enumerate(labels)}; enc = lambda ls: np.array([l2i.get(l, -1) for l in ls])
    ytr, yva, yte = enc(trl), enc(val), enc(tel); K = len(labels); os.makedirs(a.out_dir, exist_ok=True)
    col = lambda xs: np.array(xs, dtype=object).reshape(-1, 1).astype(str)
    for seed in a.seeds:
        for name in a.models:
            keras.utils.set_random_seed(seed)
            vec = layers.TextVectorization(max_tokens=a.max_tokens, output_sequence_length=a.seq_len, standardize="lower_and_strip_punctuation")
            vec.adapt(tf.constant(trx))                                     # vocabulary from TRAIN text only
            m = build(name, vec, K); m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
            class T(keras.callbacks.Callback):
                def on_train_begin(s, logs=None): s.t = []
                def on_epoch_begin(s, e, logs=None): s.t0 = time.time()
                def on_epoch_end(s, e, logs=None): s.t.append(time.time() - s.t0)
            tm = T(); iv = yva >= 0
            h = m.fit(tf.constant(trx), ytr, validation_data=(tf.constant([vax[i] for i in np.where(iv)[0]]), yva[iv]), epochs=a.epochs, batch_size=a.bs, verbose=0,
                      callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True), tm])
            pred = lambda xs: np.concatenate([m(tf.constant(xs[i:i + 512]), training=False).numpy() for i in range(0, len(xs), 512)])
            tag = f"{name}_seed{seed}"; mp = f"{a.out_dir}/{tag}.keras"; m.save(mp)
            np.savez(f"{a.out_dir}/{tag}_logits.npz", val_logits=pred(vax), val_y=yva, test_logits=pred(tex), test_y=yte, labels=labels)
            info = dict(model=name, seed=seed, params=int(m.count_params()), trainable_params=int(sum(np.prod(w.shape) for w in m.trainable_weights)),
                        epochs_run=len(h.history["loss"]), best_epoch=int(np.argmin(h.history["val_loss"])) + 1, train_time_s=float(sum(tm.t)), epoch_s=tm.t,
                        file_mb=os.path.getsize(mp) / 2**20, history={k: [float(x) for x in v] for k, v in h.history.items()},
                        gpu=[d.name for d in tf.config.list_physical_devices("GPU")], tf=tf.__version__, keras=keras.__version__)
            json.dump(info, open(f"{a.out_dir}/{tag}_info.json", "w"), indent=1)
            print(f"{tag}: params {info['params']:,} | epochs {info['epochs_run']} | train {info['train_time_s']:.0f}s | best val_acc {max(h.history['val_accuracy']):.4f}", flush=True)

def bench(a):
    import tensorflow as tf, keras
    from common import read_split
    tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(1)
    t0 = time.perf_counter(); m = keras.saving.load_model(a.model_path); load_s = time.perf_counter() - t0
    texts = read_split(f"{a.data_dir}/test.csv")[0]; rng = np.random.RandomState(0)
    texts = [texts[i] for i in rng.choice(len(texts), a.n_inputs, replace=False)]      # same 100 inputs as the DistilBERT benchmark
    fn = tf.function(lambda x: m(x, training=False)); xs = [tf.constant([[t]]) for t in texts]
    for i in range(a.warmup): fn(xs[i % len(xs)]).numpy()
    ts = []
    for i in range(a.reps):
        t = time.perf_counter(); fn(xs[i % len(xs)]).numpy(); ts.append((time.perf_counter() - t) * 1e3)   # string in -> logits out (includes tokenisation)
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print("@@" + json.dumps(dict(load_s=load_s, end_to_end_ms=dict(p50=float(np.percentile(ts, 50)), p95=float(np.percentile(ts, 95)), mean=float(np.mean(ts))), peak_ram_mb=hwm, threads=a.threads)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="train"); ap.add_argument("--data_dir", required=True); ap.add_argument("--out_dir", default=".")
    ap.add_argument("--models", nargs="+", default=["ann", "cnn", "bilstm"]); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--seq_len", type=int, default=40)
    ap.add_argument("--max_tokens", type=int, default=20000); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--model_path"); ap.add_argument("--reps", type=int, default=300); ap.add_argument("--warmup", type=int, default=30); ap.add_argument("--n_inputs", type=int, default=100)
    a = ap.parse_args(); (train if a.mode == "train" else bench)(a)
