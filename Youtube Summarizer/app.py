from flask import Flask, render_template, request, send_file, session, render_template_string, redirect, url_for, jsonify
import os
import whisper
import yt_dlp
from transformers import pipeline
from xhtml2pdf import pisa
import io
import re
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from flask import jsonify

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ========== New Welcome Page Setup ==========
@app.before_request
def redirect_to_welcome():
    if not session.get("seen_welcome") and request.endpoint == "index":
        return redirect(url_for("welcome"))

@app.route("/welcome")
def welcome():
    return render_template("welcome.html")

@app.route("/go-to-main")
def go_to_main():
    session["seen_welcome"] = True
    return redirect(url_for("index"))
# ============================================

# Load Whisper model
whisper_model = whisper.load_model("base")

# Load summarizer
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small", framework="pt")

# LangChain + Groq LLM
llm = ChatGroq(
    api_key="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",
    model="llama3-8b-8192",
    temperature=0.0
)

# MCQ prompt template
mcq_prompt = PromptTemplate(
    input_variables=["context", "num_questions"],
    template="""
You are an AI assistant generating multiple-choice questions (MCQs) from the following text:

{context}

Generate {num_questions} MCQs with:
- A question
- Three options (A, B, C)
- Correct answer clearly marked at the end

Format:
MCQ
Question: [question]
A) [option A]
B) [option B]
C) [option C]
Correct Answer: [correct option]
"""
)

mcq_chain = LLMChain(llm=llm, prompt=mcq_prompt)


def parse_mcqs(raw_text):
    pattern = r"Question:\s*(.*?)\nA\)\s*(.*?)\nB\)\s*(.*?)\nC\)\s*(.*?)\nCorrect Answer:\s*([ABC])"
    matches = re.findall(pattern, raw_text, re.DOTALL)
    mcqs = []
    for i, match in enumerate(matches):
        question, a, b, c, correct = match
        options = [a.strip(), b.strip(), c.strip()]
        correct_index = ord(correct.strip().upper()) - ord('A')
        if 0 <= correct_index < 3:
            mcqs.append({
                "question": question.strip(),
                "options": options,
                "answer": options[correct_index]
            })
    return mcqs


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url = request.form.get("url")

        ydl_opts = {
    'format': 'bestaudio/best',
    'outtmpl': 'audio.%(ext)s',
    'postprocessors': [{
        'key': 'FFmpegExtractAudio',
        'preferredcodec': 'mp3',
        'preferredquality': '192',
    }],
    'quiet': True,
    'http_headers': {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept': '*/*',
    }
}



        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            return f"Error downloading audio: {e}"

        try:
            result = whisper_model.transcribe("audio.mp3")
            transcription = result["text"]
        except Exception as e:
            return f"Error transcribing audio: {e}"

        try:
            max_chunk = 800
            chunks = [transcription[i:i+max_chunk] for i in range(0, len(transcription), max_chunk)]
            summary = ""
            for chunk in chunks:
                sum_text = summarizer(chunk, max_length=100, min_length=30, do_sample=False)[0]['summary_text']
                summary += sum_text + " "

            session["summary"] = summary.strip()
            session["mcqs"] = None
        except Exception as e:
            return f"Error summarizing: {e}"
        finally:
            if os.path.exists("audio.mp3"):
                os.remove("audio.mp3")

        return redirect(url_for("index"))

    return render_template("index.html", summary=session.get("summary"), mcqs=session.get("mcqs"), mcqs_raw=session.get("mcqs_raw"))



@app.route("/generate-mcq")
def generate_mcq():
    summary = session.get("summary", "")
    if not summary:
        return redirect(url_for("index"))

    try:
        raw_mcqs = mcq_chain.run({"context": summary, "num_questions": 5}).strip()
        parsed_mcqs = parse_mcqs(raw_mcqs)
        session["mcqs"] = parsed_mcqs
        session["mcqs_raw"] = raw_mcqs  # ✅ Store raw MCQ output
    except Exception as e:
        session["mcqs"] = []
        session["mcqs_raw"] = "Error generating MCQs."
        print("MCQ Generation Error:", str(e))

    return redirect(url_for("index"))

@app.route("/download-mcq-pdf")
def download_mcq_pdf():
    raw_mcqs = session.get("mcqs_raw", "No MCQs available.")
    html = render_template_string("""
    <html>
    <head><meta charset="UTF-8"></head>
    <body>
        <h2>Generated MCQs</h2>
        <pre style="font-family: Arial; font-size: 11pt;">{{ mcqs }}</pre>
    </body>
    </html>
    """, mcqs=raw_mcqs)

    pdf_stream = io.BytesIO()
    pisa_status = pisa.CreatePDF(io.StringIO(html), dest=pdf_stream)

    if pisa_status.err:
        return "Error generating PDF", 500

    pdf_stream.seek(0)
    return send_file(pdf_stream, download_name="mcqs.pdf", as_attachment=True)


@app.route("/download-pdf")
def download_pdf():
    summary = session.get("summary", "No summary available.")
    html = render_template_string("""
    <html>
    <head><meta charset=\"UTF-8\"></head>
    <body>
        <h2>YouTube Video Summary</h2>
        <p style=\"font-family: Arial; font-size: 12pt;\">{{ summary }}</p>
    </body>
    </html>
    """, summary=summary)

    pdf_stream = io.BytesIO()
    pisa_status = pisa.CreatePDF(io.StringIO(html), dest=pdf_stream)

    if pisa_status.err:
        return "Error generating PDF", 500

    pdf_stream.seek(0)
    return send_file(pdf_stream, download_name="summary.pdf", as_attachment=True)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("question")
    summary = session.get("summary", "")

    if not summary:
        return jsonify({"answer": "No summary available to answer from."})

    # Prompt
    prompt = f"""You are a helpful assistant. Use the following summary to answer the question.

Summary: {summary}

Question: {question}
Answer:"""

    try:
        response = llm.invoke(prompt)
        return jsonify({"answer": response.content.strip()})
    except Exception as e:
        return jsonify({"answer": f"Error: {str(e)}"})



if __name__ == "__main__":
    app.run(debug=True)
