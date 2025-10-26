import os, torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ---------------- Config ----------------
MODEL_ID  = os.getenv("MODEL_ID", "RahimAhmed/gemma-medical-soap-summary")

SYSTEM_INSTRUCTIONS = (
    "You are a clinical scribe. Write a concise SOAP-style note in plain text with sections:"
    " Subjective, Objective, Assessment, Plan. Do not include PHI."
)

# ---------------- Model load (8-bit by default; optional 4-bit) ----------------
if os.getenv("LOAD_4BIT", "0") == "1": # Changed LOAD_4BIT to check env var directly
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
else:
    bnb = BitsAndBytesConfig(load_in_8bit=True)

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb,
    low_cpu_mem_usage=True,
)
model.eval()

# ---------------- Prompt helpers ----------------
def build_messages(dialogue: str):
    # Single user turn (Gemma-1.1 chat style). Ask for plain text SOAP (no JSON).
    return [{
        "role": "user",
        "content": (
            f"{SYSTEM_INSTRUCTIONS}\n\n"
            "Summarize the following medical chat into a SOAP note in plain text (no JSON).\n\n"
            "<conversation>\n"
            f"{dialogue.strip()}\n"
            "</conversation>\n"
            "Return only the SOAP note text."
        ),
    }]

# ---------------- Inference ----------------
def summarize(dialogue: str,
              max_new_tokens: int,
              temperature: float,
              top_p: float,
              repetition_penalty: float,
              seed: int):
    if not dialogue or not dialogue.strip():
        return ""

    # Build chat-templated prompt
    prompt = tok.apply_chat_template(
        build_messages(dialogue),
        tokenize=False,
        add_generation_prompt=True,  # append assistant/model prefix
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    if seed >= 0:
        torch.manual_seed(int(seed))

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=(temperature > 0),
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    # Return only the newly generated tokens (no prompt echo)
    gen_ids = out[0][inputs["input_ids"].shape[-1]:]
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text

# ---------------- Gradio UI ----------------
with gr.Blocks(
    css="""
    .narrow { max-width: 900px; margin: 0 auto; }
    .center { text-align: center; }
    """
) as demo:
    with gr.Column(elem_classes=["narrow"]):
        gr.Markdown("# Medical SOAP Summarizer", elem_classes=["center"])
        gr.Markdown("### Fine-tuned **Gemma 2B** for SOAP summarization. Returns a plain-text SOAP note.")
        gr.Markdown("> ⚠️ This Space runs on the free **CPU** tier. The first call may take 2–5 minutes to warm up; long outputs (>500 tokens) can take **3–5+ minutes**.")
        gr.Markdown("> 💡 Click an example to load a sample dialogue, or paste your own conversation below.")

    with gr.Row():
        with gr.Column(scale=1):
            dialogue = gr.Textbox(
                lines=16,
                label="Conversation",
                placeholder="Paste the medical chat transcript…"
            )

            with gr.Accordion("Advanced settings", open=False):
                max_new = gr.Slider(64, 1024, value=400, step=16, label="Max new tokens")
                temperature = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Temperature")
                top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.05, label="Top-p")
                repetition_penalty = gr.Slider(1.0, 2.0, value=1.05, step=0.01, label="Repetition penalty")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")

            with gr.Row():
                run = gr.Button("Summarize", variant="primary")
                clear = gr.Button("Clear")

            gr.Examples(
                examples=[[
                    """Doctor: Hello, what brings you in today?
Patient: Intermittent chest discomfort for 2 days, worse with exertion.
Doctor: Any shortness of breath?
Patient: Mild. No nausea. Took ibuprofen with slight relief.
Doctor: PMH?
Patient: Hypertension on amlodipine. Non-smoker.
Doctor: Vitals: BP 148/92, HR 88, SpO2 99%."""
                ]],
                inputs=[dialogue],
                label="Example"
            )

        with gr.Column(scale=1):
            output = gr.Textbox(lines=16, label="SOAP Summary (text)")

    run.click(
        summarize,
        inputs=[dialogue, max_new, temperature, top_p, repetition_penalty, seed],
        outputs=[output],
    )
    clear.click(lambda: ("", ""), inputs=None, outputs=[dialogue, output])

demo.queue(max_size=10).launch()
