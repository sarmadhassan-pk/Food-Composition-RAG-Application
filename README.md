# Pakistan Food Composition RAG

Ask questions about the *Food Composition Table for Pakistan (Revised 2001)*.
FAISS (built at startup) finds the relevant pages; a Groq vision model reads them.
The PDF is a scan, so the page index is written by hand in `app.py`.

Keep `Book_Food_Composition_Table_for_Pakistan_.pdf` next to `app.py` (exact name).
Get a free API key at https://console.groq.com/keys. Never commit it.

## Colab
Upload `app.py`, `requirements.txt` and the PDF, then run:

    !pip install -q -r requirements.txt
    import os, getpass
    os.environ["GROQ_API_KEY"] = getpass.getpass("Groq key: ")
    !COLAB_RELEASE_TAG=1 python app.py

Open the `gradio.live` link that appears.

## GitHub
New repository > Add file > Upload files > add `app.py`, `requirements.txt`,
`readme.md` and the PDF > Commit.

## Render
1. New > Web Service > connect the repository.
2. Language: Python 3. Instance type: Free.
3. Build command: `pip install -r requirements.txt`
4. Start command: `python app.py`
5. Environment variables: `GROQ_API_KEY` = your key, `PYTHON_VERSION` = `3.11.11`
6. Deploy.

## Limits
- Each answer reads the 2 best-matching table sections. Whole-book questions
  ("which food has the most iron?") are NOT reliable.
- Check important numbers against the cited page. The data dates from 2001.
- Groq's free tier has per-minute and daily caps.
- Free Render services sleep when idle, so the first request is slow.
