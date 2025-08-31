from sklearn.metrics import accuracy_score, precision_recall_fscore_support




def metrics_for_logits(logits, y_true):
    y_pred = logits.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1}