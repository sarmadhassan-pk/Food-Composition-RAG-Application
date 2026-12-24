"""RAG over the (scanned) Food Composition Table for Pakistan, 2001.
FAISS finds the right table pages; a Groq vision model reads them."""
import base64, os, re
import faiss, fitz, numpy as np, streamlit as st
from fastembed import TextEmbedding
from groq import Groq

PDF = os.getenv("PDF_PATH", "Book_Food_Composition_Table_for_Pakistan_.pdf")
MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

# (PDF page numbers, searchable topics separated by ';')
INDEX = [
 ((2,3), "preface, malnutrition in Pakistan; desirable dietary pattern; Pakistani food basket 2100 calories"),
 ((4,), "recommended daily allowance RDA by age and sex: energy, protein, iron, vitamin, pregnant, lactating, children, men, women"),
 ((5,), "child growth chart"),
 ((9,10), "methodology, sampling, how energy, protein, fat, fibre, carbohydrate, iodine were analysed"),
 ((11,), "method for vitamin C, vitamin A, cholesterol analysis"),
 ((13,14), "barley jou; maize corn flour makai; corn flakes; corn bread; millet bajra; oats; rye; rice chawal raw, boiled, fried; sorghum"),
 ((15,16), "sorghum bread; vermicelli savian; wheat flour atta; maida; suji semolina; naan; chapati roti; paratha; puri; double roti bread; biscuit"),
 ((17,18), "broad bean lobia; chickpea chana; cowpea rawan; kidney bean; lentil masoor dal"),
 ((19,20), "mung bean dal; mash urad dal; pigeon pea arhar; garden pea matar; soybean; sunflower seed"),
 ((21,22), "tori sponge gourd; bottle gourd kaddu; bitter gourd karela; brinjal eggplant baingan; cauliflower; cucumber; cabbage; kulfa; okra bhindi; lettuce; kachnar"),
 ((23,24), "mustard leaves sarson saag; mongra; mint podina; mushroom; capsicum; green chilli; pumpkin; spinach palak; tomato; tinda"),
 ((25,26), "beetroot; carrot gajar; arvi; garlic; ginger; onion; potato aloo; radish mooli; turnip shalgam"),
 ((27,28), "ajwain; cardamom; cinnamon; cumin zeera; liquorice; clove; turmeric haldi; coriander dhania; black pepper"),
 ((29,30), "apple; apricot; banana; blackberry; dates khajur; fig; grapes; guava; jaman; lemon; lychee; lime; loquat; mango; melon sarda"),
 ((31,32), "watermelon; mulberry; kinnow; orange malta; peach; pear; persimmon; pineapple; plum; pomegranate; papaya; phalsa; strawberry; ber"),
 ((33,34), "almond badam; anise saunf; walnut; betel nut; cashew; coconut; chilgoza; pistachio; poppy seed; peanut; sesame til; raisin"),
 ((35,36), "lassi; dahi curd; yogurt; paneer cheese; cream; buffalo, cow, goat, human milk; dried milk powder; ice cream"),
 ((37,38), "beef; liver; kidney; heart; buffalo meat; chicken meat; duck; goat mutton; sheep; pigeon; crab"),
 ((39,40), "fish rohu, pomfret, soal, surmai; lobster; prawn; shrimp"),
 ((41,42), "egg white, egg yolk, whole egg, boiled egg; duck egg"),
 ((43,44), "butter; ghee; dalda; corn, soybean, sunflower, cotton, olive, sesame, coconut cooking oil"),
 ((45,46), "sugar; gur jaggery; honey; barfi; jalebi; khoya; sohan halwa; soft drinks cola; juice; coffee; black tea; green tea"),
 ((48,49), "weaning baby food for infants; khichri; rice kheer; feerni"),
 ((50,), "baby food wheat dalia; banana kheer"),
 ((51,52), "supplementary food mixes for children"),
 ((54,55), "cooked dishes nutrition: chapati; daal masoor curry; aloo gosht; kidney bean curry; kofta"),
 ((56,57), "cooked dishes nutrition: pulao; shami kabab; chapli kabab; chicken curry; haleem; fried fish; sajji; biryani"),
 ((58,), "sweet dishes nutrition: suji halwa; zarda; kheer; gajar halwa"),
 ((60,61), "recipe ingredients and method: chapati, daal masoor, aloo gosht, kidney beans, kofta"),
 ((62,63), "recipe ingredients and method: pulao, shami kabab, chapli kabab, chicken curry"),
 ((64,65), "recipe ingredients and method: haleem, fried fish, sajji, biryani, suji halwa, zarda"),
 ((66,), "recipe ingredients and method: kheer, gajar halwa"),
 ((67,), "statistical comparison of 2001 table with 1985 table"),
]

st.set_page_config(page_title="Pakistan Food Composition Assistant")

# Embeddings and FAISS index are built once at startup, then cached
topics = [(t.strip(), i) for i, (_, text) in enumerate(INDEX) for t in text.split(";")]

@st.cache_resource(show_spinner="Creating embeddings...")
def load():
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=1)
    v = np.array(list(model.embed([t for t, _ in topics], batch_size=16)), dtype="float32")
    faiss.normalize_L2(v)
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    return model, index

embedder, index = load()

def embed(texts):
    v = np.array(list(embedder.embed(texts, batch_size=16)), dtype="float32")
    faiss.normalize_L2(v)
    return v

doc = fitz.open(PDF)

def retrieve(question, k=2):
    # Also search each half of "apple vs mango" style questions
    parts = [p for p in re.split(r"\bvs\.?\b|\band\b|\bor\b|,", question) if len(p.strip()) > 2]
    queries = [question] + parts
    scores, ids = index.search(embed(queries), 5)
    best = {}
    for q, (row_s, row_i) in enumerate(zip(scores, ids)):
        for s, i in zip(row_s, row_i):
            chunk = topics[i][1]
            # exact word matches count extra (helps short food names)
            words = set(re.findall(r"\w{3,}", queries[q].lower()))
            s += 0.3 * bool(words & set(re.findall(r"\w{3,}", topics[i][0].lower())))
            best[chunk] = max(best.get(chunk, -1), s)
    return sorted(best, key=best.get, reverse=True)[:k]

def page_image(pages):
    """Stack a chunk's pages (names page + minerals page) into one JPEG."""
    pix = [doc[p - 1].get_pixmap(dpi=100, colorspace=fitz.csRGB) for p in pages]
    canvas = fitz.open()
    page = canvas.new_page(width=max(x.width for x in pix), height=sum(x.height for x in pix))
    y = 0
    for x in pix:
        page.insert_image(fitz.Rect(0, y, x.width, y + x.height), pixmap=x)
        y += x.height
    jpg = page.get_pixmap().tobytes("jpeg", jpg_quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()

SYSTEM = """You answer questions using ONLY the attached pages of the Food Composition Table for Pakistan (2001).
Table values are per 100 g edible portion. Two-page tables are linked by Sr. No.: read the row carefully.
State units, show any calculation, and cite printed page numbers. If the pages lack the answer, say so.
Do not guess. Flag values that look like printing errors. Reply in the user's language."""

def answer(question, history):
    if not os.getenv("GROQ_API_KEY"):
        return "GROQ_API_KEY is not set."
    # Carry the previous question so follow-ups like "and its iron?" work
    previous = [m["content"] for m in history if m["role"] == "user"][-1:]
    query = " ".join(previous + [question]) if len(question.split()) < 6 else question
    chunks = retrieve(query)
    content = [{"type": "text", "text": f"Previous question: {previous}\nQuestion: {question}"}]
    content += [{"type": "image_url", "image_url": {"url": page_image(INDEX[c][0])}} for c in chunks]
    try:
        reply = Groq().chat.completions.create(
            model=MODEL, temperature=0, max_completion_tokens=900,
            reasoning_effort="none",
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        ).choices[0].message.content
    except Exception as e:
        return f"Groq error (free-tier limit? wait a minute and retry): {e}"
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    pages = ", ".join(str(p) for c in chunks for p in INDEX[c][0])
    return f"{reply}\n\n_Searched PDF pages: {pages}_"

st.title("Pakistan Food Composition Assistant")
st.caption("Example: Calories in 250 g chicken biryani?")

# Streamlit secrets -> environment variable
try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass

history = st.session_state.setdefault("history", [])
for m in history:
    st.chat_message(m["role"]).markdown(m["content"])

if question := st.chat_input("Ask about any food in the table"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"), st.spinner("Reading the table..."):
        reply = answer(question, history)
        st.markdown(reply)
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
