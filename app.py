import re
import difflib
from flask import Flask, render_template, request, flash
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = "This is plagiarism_checker web app." 
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  
ALLOWED_EXTENSIONS = {'txt'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def read_uploaded_file(f):
    """Read uploaded file (we only allow plain text .txt in this simple version)."""
    raw = f.read()
    # raw might be bytes, decode if needed
    if isinstance(raw, bytes):
        try:
            return raw.decode('utf-8', errors='ignore')
        except Exception:
            return raw.decode('latin-1', errors='ignore')
    return raw


def preprocess(text):
    """Minimal cleaning: lowercase + collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def calculate_tfidf_similarity(text1, text2):
    """Return cosine similarity (0..1) between two documents using TF-IDF."""
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf = vectorizer.fit_transform([text1, text2])
    sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return float(sim)


def sentence_level_matches(text1, text2, threshold=0.75):
    """
    Return list of (s1, best_match_s2, score) for sentences in text1 that
    have a best-match in text2 with similarity >= threshold.
    """
    # Simple sentence splitter — enough for MVP
    split_pattern = r'(?<=[.!?])\s+'
    sents1 = [s.strip() for s in re.split(split_pattern, text1) if s.strip()]
    sents2 = [s.strip() for s in re.split(split_pattern, text2) if s.strip()]

    matches = []
    for s1 in sents1:
        best_s2 = ""
        best_score = 0.0
        for s2 in sents2:
            ratio = difflib.SequenceMatcher(None, s1, s2).ratio()
            if ratio > best_score:
                best_score = ratio
                best_s2 = s2
                
        if best_score >= threshold:
            matches.append({
                "s1": s1,
                "s2": best_s2,
                "score": round(best_score, 4)
            })
            
    return matches


@app.route("/", methods=['GET', 'POST'])
def index():
    if request.method == "POST":
        # Accept either pasted text or uploaded .txt files for each input
        text1 = ""
        text2 = ""

        file1 = request.files.get('file1')
        file2 = request.files.get('file2')
        paste1 = request.form.get('paste1', '').strip()
        paste2 = request.form.get('paste2', '').strip()

        # Preference: uploaded file overrides pasted text if present
        if file1 and file1.filename:
            if not allowed_file(file1.filename):
                flash("File 1: only .txt files are allowed.")
                return render_template('index.html')
            text1 = read_uploaded_file(file1)
        else:
            text1 = paste1

        if file2 and file2.filename:
            if not allowed_file(file2.filename):
                flash("File 2: only .txt files are allowed.")
                return render_template('index.html')
            text2 = read_uploaded_file(file2)
        else:
            text2 = paste2

        if not text1 or not text2:
            flash("Please provide text for BOTH inputs (either paste text or upload .txt files).")
            return render_template('index.html')

        # Preprocess
        clean1 = preprocess(text1)
        clean2 = preprocess(text2)

        # Document-level TF-IDF similarity
        try:
            sim = calculate_tfidf_similarity(clean1, clean2)
        except ValueError:
            # happens if TF-IDF fails (e.g., empty after stopword removal)
            sim = 0.0

        percent = round(sim * 100, 2)

        # Sentence-level matching (use a lower threshold if you like)
        sentence_matches = sentence_level_matches(text1, text2, threshold=0.75)

        return render_template('result.html',
                               percent=percent,
                               sim_score=sim,
                               matches=sentence_matches,
                               text1=text1,
                               text2=text2)
    return render_template('index.html')


if __name__ == "__main__":
    app.run(debug=True)
