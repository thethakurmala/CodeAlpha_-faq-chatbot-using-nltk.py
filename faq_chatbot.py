import customtkinter as ctk
from tkinter import messagebox, scrolledtext
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Download NLTK data (already done)
try:
    nltk.data.find('tokenizers/punkt_tab')
except:
    nltk.download('punkt_tab')

# ------------------- FAQ DATA -------------------
faqs = [
    "What is the internship duration?||The internship is 2 months long.",
    "How many tasks do I need to complete?||You need to complete any 2 or 3 tasks out of 4.",
    "Will I get a certificate?||Yes, you will get a QR-verified completion certificate.",
    "Can I get a Letter of Recommendation?||Yes, based on your performance.",
    "How to submit my project?||Use the submission form shared in WhatsApp group.",
    "Do I need to pay?||No, this is a free internship.",
    "What is CodeAlpha?||CodeAlpha is a leading tech education platform.",
    "Will I get job support?||Yes, resume building and placement support is provided.",
    "What are the tasks?||1. Language Translator, 2. Chatbot, 3. Music Generator, 4. Object Detection",
    "When is the deadline?||Complete within the given time frame mentioned in WhatsApp."
]

questions = [q.split("||")[0].strip() for q in faqs]
answers = [a.split("||")[1].strip() for a in faqs]

vectorizer = TfidfVectorizer(tokenizer=word_tokenize, stop_words='english', lowercase=True)
X = vectorizer.fit_transform(questions)

# ------------------- GUI -------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("FAQ Chatbot - CodeAlpha")
app.geometry("800x700")

# Title
ctk.CTkLabel(app, text="CodeAlpha Internship FAQ Bot", font=("Arial", 26, "bold")).pack(pady=15)

# Tabs
tabview = ctk.CTkTabview(app, width=750, height=520)
tabview.pack(pady=10)
tabview.add("Chat")
tabview.add("All FAQs")
tabview.add("Search")

# --- TAB 1: CHAT ---
chat_frame = tabview.tab("Chat")

chat_display = scrolledtext.ScrolledText(chat_frame, width=85, height=18, state='disabled', bg="#2b2b2b", fg="white")
chat_display.pack(pady=10)

input_frame = ctk.CTkFrame(chat_frame)
input_frame.pack(pady=5)

entry = ctk.CTkEntry(input_frame, width=520, placeholder_text="Type your question or click a suggested one...")
entry.pack(side="left", padx=5)

def send_chat():
    user_msg = entry.get().strip()
    if not user_msg:
        return
    chat_display.config(state='normal')
    chat_display.insert("end", f"You: {user_msg}\n")
    entry.delete(0, "end")

    user_vec = vectorizer.transform([user_msg.lower()])
    sim = cosine_similarity(user_vec, X)
    idx = np.argmax(sim)
    confidence = sim[0][idx]

    if confidence > 0.15:
        reply = answers[idx]
    else:
        reply = "I don't know. Try clicking a suggested question or check 'All FAQs' tab!"

    chat_display.insert("end", f"Bot: {reply}\n\n")
    chat_display.config(state='disabled')
    chat_display.see("end")

ctk.CTkButton(input_frame, text="Send", command=send_chat).pack(side="left", padx=5)

# --- SUGGESTED QUESTIONS ---
suggestions = [
    "What is the internship duration?",
    "How many tasks do I need to complete?",
    "Will I get a certificate?",
    "How to submit my project?",
    "Do I need to pay?"
]

def suggest_question(q):
    entry.delete(0, "end")
    entry.insert(0, q)

suggest_frame = ctk.CTkFrame(chat_frame)
suggest_frame.pack(pady=8)

ctk.CTkLabel(suggest_frame, text="Suggested Questions:", font=("Arial", 12, "bold")).pack()
for q in suggestions:
    btn = ctk.CTkButton(suggest_frame, text=q, width=700, height=30, command=lambda x=q: suggest_question(x))
    btn.pack(pady=2)

# --- TAB 2: ALL FAQS ---
faq_frame = tabview.tab("All FAQs")
faq_text = scrolledtext.ScrolledText(faq_frame, width=85, height=28, bg="#2b2b2b", fg="lightgreen")
faq_text.pack(pady=10)

def show_all_faqs():
    faq_text.delete(1.0, "end")
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        faq_text.insert("end", f"Q{i}: {q}\nAns: {a}\n\n{'-'*70}\n")
    faq_text.config(state='disabled')

ctk.CTkButton(faq_frame, text="Load All FAQs", command=show_all_faqs).pack(pady=5)

# --- TAB 3: SEARCH ---
search_frame = tabview.tab("Search")
search_entry = ctk.CTkEntry(search_frame, width=520, placeholder_text="Search keywords (e.g., certificate, submit, tasks)...")
search_entry.pack(pady=10)

search_result = scrolledtext.ScrolledText(search_frame, width=85, height=22, bg="#2b2b2b", fg="yellow")
search_result.pack(pady=10)

def search_faq():
    query = search_entry.get().strip().lower()
    if not query:
        return
    search_result.delete(1.0, "end")
    found = False
    for q, a in zip(questions, answers):
        if query in q.lower() or query in a.lower():
            search_result.insert("end", f"Q: {q}\nA: {a}\n\n{'-'*60}\n")
            found = True
    if not found:
        search_result.insert("end", "No match found. Try different words.")
    search_result.config(state='disabled')

ctk.CTkButton(search_frame, text="Search", command=search_faq).pack(pady=5)

# Welcome
chat_display.config(state='normal')
chat_display.insert("end", "Bot: Hello! I'm your CodeAlpha FAQ Assistant.\n")
chat_display.insert("end", "You can:\n")
chat_display.insert("end", "• Type your question\n")
chat_display.insert("end", "• Click a suggested question\n")
chat_display.insert("end", "• Go to 'All FAQs' or 'Search' tab\n\n")
chat_display.config(state='disabled')

# Footer
ctk.CTkLabel(app, text="Made with ❤️ by Mala Kumari | CodeAlpha Internship", font=("Arial", 11)).pack(side="bottom", pady=12)

app.mainloop()