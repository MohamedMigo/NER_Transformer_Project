import gradio as gr
from transformers import pipeline

# 1. Load the fine-tuned model and tokenizer
model_path = "./ner_model"
ner_pipeline = pipeline("ner", model=model_path, tokenizer=model_path, aggregation_strategy="simple")

# 2. Function to process text and format it for Gradio's HighlightedText
def extract_entities(text):
    results = ner_pipeline(text)
    
    # Gradio expects a list of tuples: [(text_chunk, entity_label), ...]
    output = []
    last_end = 0
    
    for ent in results:
        start = ent['start']
        end = ent['end']
        label = ent['entity_group']
        
        # Add the normal text before the entity
        if start > last_end:
            output.append((text[last_end:start], None))
        
        # Add the entity text with its label
        output.append((text[start:end], label))
        last_end = end
        
    # Add any remaining text after the last entity
    if last_end < len(text):
        output.append((text[last_end:], None))
        
    return output

# 3. Create the Gradio Interface
demo = gr.Interface(
    fn=extract_entities,
    inputs=gr.Textbox(
        lines=5, 
        placeholder="Enter your text here... e.g. Nour Eldin and Basem Hesham are building a smart system in Cairo."
    ),
    outputs=gr.HighlightedText(
        label="Extracted Entities",
        color_map={"PER": "blue", "ORG": "green", "LOC": "red", "MISC": "purple"}
    ),
    title="🕵️‍♂️ AI Named Entity Recognition (NER)",
    description="An advanced NLP pipeline powered by a fine-tuned DistilBERT transformer. It automatically extracts and classifies Persons (PER), Organizations (ORG), Locations (LOC), and Miscellaneous (MISC) entities from raw text.",
    theme="default"
)

if __name__ == "__main__":
    demo.launch()