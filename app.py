import gradio as gr
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
    top_k=None,
)

def analyser(texte):
    if not texte or not texte.strip():
        return "Veuillez saisir un texte."
    scores = classifier(texte)[0]
    meilleur = max(scores, key=lambda s: s["score"])
    return f"{meilleur['label']} ({meilleur['score']:.0%})"

demo = gr.Interface(
    fn=analyser,
    inputs=gr.Textbox(lines=4, label="Texte à analyser"),
    outputs=gr.Textbox(label="Sentiment prédit"),
    title="Classification de sentiments",
    description="Prédit : positive, negative ou neutral.",
    examples=[["J'adore ce produit !"], ["C'est très décevant."], ["Le train part à 8h."]],
)

demo.launch()
