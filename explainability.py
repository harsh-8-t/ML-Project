import shap

def shap_summary_plot(model, X_sample):
    explainer = shap.Explainer(model)
    shap_values = explainer(X_sample)
    shap.summary_plot(shap_values, X_sample, plot_type="bar")

def shap_waterfall_plot(model, X_sample, idx=0):
    explainer = shap.Explainer(model)
    shap_values = explainer(X_sample)
    shap.plots.waterfall(shap_values[idx])
