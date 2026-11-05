"""зАмок / замОк 
Запуск:  python train.py --data замок.test
"""
import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold   
from gensim.models import Word2Vec
from nltk.tokenize import sent_tokenize
from gensim.utils import simple_preprocess

from preprocessing import load_dataframe, CASTLE, LOCK, PLACEHOLDERS


W2V_PARAMS = dict(
    min_count=1,
    window=4,
    vector_size=100,
    negative=10,
    alpha=0.03,
    min_alpha=0.0007,
    sample=0,
    sg=1,
    seed=1,
    workers=1,
)
EPOCHS = 30


# Получаем лист слов 
class MySentences(object):
    def __init__(self, docs):
        self.corpus = docs

    def __iter__(self):
        for doc in self.corpus:
            doc_sentences = sent_tokenize(doc)
            for sent in doc_sentences:
                yield simple_preprocess(sent)  


def train_w2v(texts):
    sentences = MySentences(texts)
    w2v_model = Word2Vec(**W2V_PARAMS)
    w2v_model.build_vocab(sentences)                       # Получаем словарь
    w2v_model.train(sentences, total_examples=w2v_model.corpus_count,
                    epochs=EPOCHS, report_delay=1)         # Обучение
    return w2v_model


def predict_proba_lock(model, text_ready):
    """P(замОк | контекст). Для каждой метки суммируем скалярные произведения
    её вектора с выходными векторами слов контекста (то, что оптимизирует skip-gram)."""
    kv = model.wv.key_to_index
    ids = [kv[t] for t in simple_preprocess(text_ready)
           if t in kv and t not in PLACEHOLDERS]
    if not ids:
        return 0.5
    ctx = model.syn1neg[ids]
    diff = float((ctx @ model.wv[LOCK]).sum() - (ctx @ model.wv[CASTLE]).sum())
    return 1.0 / (1.0 + np.exp(-np.clip(diff, -30, 30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="zamok_w2v.model")
    a = ap.parse_args()

    df = load_dataframe(a.data)
    print(df[["text_ready", "label"]].head())
    print("примеров:", len(df), "| зАмок:", (df.label == 0).sum(), "| замОк:", (df.label == 1).sum())

    # Оценка: 5-fold CV (word2vec обучается только на train-части)
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.label):
        m = train_w2v(df.text_ready.iloc[tr].tolist())
        pred = [int(predict_proba_lock(m, t) > 0.5) for t in df.text_ready.iloc[te]]
        accs.append(np.mean(np.array(pred) == df.label.iloc[te].values))
        print("fold acc: %.3f" % accs[-1])
    print("CV accuracy: %.3f ± %.3f" % (np.mean(accs), np.std(accs)))

    # Финальная модель на всех данных
    model = train_w2v(df.text_ready.tolist())
    model.save(a.out)
    print("модель сохранена:", a.out)
    print(model.wv.most_similar(positive=[LOCK], topn=10))
    print(model.wv.most_similar(positive=[CASTLE], topn=10))


if __name__ == "__main__":
    main()
