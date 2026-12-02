# The Portfolio: 65/35 with a volatility brake and a bond switch

Streamlit app for group BM's Financial Modeling prospectus.

- Live app: https://financial-modelling-group-bm.streamlit.app
- Run locally (Python 3.12):

```
pip install -r requirements.txt
streamlit run app.py
```

`app.py` draws the pages and `engine.py` does the calculations, with the same rules as the submitted notebook. The app opens on a frozen price snapshot (`data/prices_snapshot.csv`), the same prices as the prospectus, and can switch to live Yahoo Finance prices.
