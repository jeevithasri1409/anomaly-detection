import shap
from lime.lime_tabular import LimeTabularExplainer

from common import score


def names(prep):
    return [n.split("__")[1] for n in prep.get_feature_names_out()]


def shap_explain(model, art, row):
    explainer = shap.KernelExplainer(lambda X: score(model, X), shap.kmeans(art["background"], 20))
    values = explainer.shap_values(row, nsamples=500)
    return dict(zip(names(art["prep"]), values[0]))


def lime_explain(model, art, row):
    explainer = LimeTabularExplainer(art["background"], mode="regression",
                                     feature_names=names(art["prep"]), discretize_continuous=False)
    return dict(explainer.explain_instance(row[0], lambda X: score(model, X), num_features=10).as_list())
