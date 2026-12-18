
import json
import os
import html
import uuid
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import subprocess
import sys

from datetime import datetime
from io import BytesIO
from sklearn.metrics.pairwise import cosine_similarity
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ShopSense Pro | AI Recommendation System",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "cleaned_products.csv")
MODEL_FILE = os.path.join(BASE_DIR, "recommendation_model.pkl")
DB_FILE = os.path.join(BASE_DIR, "shopsense.db")


# =========================================================
# 2. AUTOMATIC DATASET AND MODEL SETUP
# =========================================================

def run_setup_script(script_name):
    script_path = os.path.join(BASE_DIR, script_name)

    if not os.path.exists(script_path):
        st.error(f"Required file is missing: {script_name}")
        st.stop()

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode != 0:
            st.error(f"Could not execute {script_name}.")
            st.code(result.stderr or result.stdout)
            st.stop()

    except Exception as e:
        st.error(f"Setup error while running {script_name}: {e}")
        st.stop()


# Generate cleaned dataset if it does not exist.
if not os.path.exists(DATA_FILE):
    with st.spinner("Preparing and cleaning product datasets..."):
        run_setup_script("combine_clean_data.py")

# Confirm that the cleaned dataset was generated.
if not os.path.exists(DATA_FILE):
    st.error(
        "Cleaned product dataset could not be generated. "
        "Check that your original CSV files are inside the datasets folder."
    )
    st.stop()

# Train recommendation model if it does not exist.
if not os.path.exists(MODEL_FILE):
    with st.spinner("Training the AI recommendation model..."):
        run_setup_script("train_recommendation_model.py")

# Confirm that the model was generated.
if not os.path.exists(MODEL_FILE):
    st.error("Recommendation model could not be generated.")
    st.stop()


# =========================================================
# 3. PROFESSIONAL DASHBOARD DESIGN
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp { background-color: #F4F7FB; font-family: 'Inter', sans-serif; }
    [data-testid="stHeader"] { background-color: #F4F7FB; }
    [data-testid="stAppViewContainer"] > .main { background-color: #F4F7FB; }
    .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1500px; }

    h1, h2, h3 { color: #14213D; }
    p, label, .stMarkdown { color: #334155; }

    section[data-testid="stSidebar"] {
        background-color: #14213D;
        border-right: 1px solid #263B5A;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown { color: #F8FAFC !important; }
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; }

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #D7DFEA !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] div { color: #172033 !important; }
    ul[role="listbox"] { background-color: #FFFFFF !important; }
    li[role="option"] { color: #172033 !important; background-color: #FFFFFF !important; }
    li[role="option"]:hover { background-color: #E6F7F5 !important; }

    .stTextInput input, .stNumberInput input, .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #172033 !important;
        border-radius: 8px !important;
    }

    .hero {
        background: linear-gradient(120deg, #14213D 0%, #1D4266 65%, #087F8C 100%);
        padding: 30px 34px;
        border-radius: 18px;
        margin-bottom: 24px;
        color: white;
        box-shadow: 0 8px 24px rgba(20, 33, 61, 0.12);
    }
    .hero h1 { color: #FFFFFF !important; font-size: 34px; font-weight: 800; margin: 0 0 10px 0; }
    .hero p { color: #E2F4F7 !important; font-size: 15px; margin: 0; line-height: 1.7; }
    .hero-tag {
        display: inline-block; background: rgba(255,255,255,0.13); color: #FFFFFF;
        padding: 6px 12px; border-radius: 20px; font-size: 12px;
        margin-bottom: 14px; border: 1px solid rgba(255,255,255,0.2);
    }

    .section-title { color: #14213D; font-size: 22px; font-weight: 750; margin-top: 12px; margin-bottom: 5px; }
    .section-subtitle { color: #64748B; font-size: 13px; margin-bottom: 18px; }

    .info-panel {
        background: #FFFFFF; border: 1px solid #E2E8F0;
        padding: 18px; border-radius: 13px; margin-bottom: 16px;
    }
    .info-panel h4 { color: #14213D; margin: 0 0 7px 0; font-size: 15px; }
    .info-panel p { color: #64748B; font-size: 13px; line-height: 1.6; margin: 0; }

    .score-pill {
        display: inline-block; background: #DDF7F1; color: #087F6B;
        padding: 6px 10px; border-radius: 7px;
        font-size: 12px; font-weight: 700; margin: 4px 0 8px 0;
    }
    .price-text { color: #14213D; font-size: 23px; font-weight: 800; }
    .muted-text { color: #64748B; font-size: 12px; }

    .cart-badge {
        display: inline-block; background: #087F8C; color: #FFFFFF;
        padding: 4px 10px; border-radius: 12px;
        font-size: 12px; font-weight: 700; margin-left: 6px;
    }

    .stButton > button {
        background: #087F8C; color: #FFFFFF !important;
        border: none; border-radius: 9px;
        padding: 10px 16px; font-weight: 650; transition: 0.2s;
    }
    .stButton > button:hover { background: #066873; border: none; color: #FFFFFF !important; }

    .stLinkButton a {
        background: #087F8C !important; border-color: #087F8C !important;
        color: #FFFFFF !important; border-radius: 8px !important;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E2E8F0;
        padding: 16px; border-radius: 12px;
    }
    [data-testid="stMetricLabel"] { color: #64748B !important; }
    [data-testid="stMetricValue"] { color: #14213D !important; }

    hr { border-color: #E2E8F0; }

    .footer {
        text-align: center; color: #94A3B8;
        font-size: 12px; padding: 24px 0 5px 0;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD PRODUCT DATA
# =========================================================

@st.cache_data
def load_catalog_data():
    if not os.path.exists(DATA_FILE):
        return pd.DataFrame()

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "product_name", "category", "about_product", "product_link",
        "display_price", "discount_percentage", "rating", "rating_count"
    ]

    for col in required_columns:
        if col not in df.columns:
            df[col] = ""

    if "img_link" not in df.columns:
        df["img_link"] = ""

    text_columns = [
        "product_name", "category", "about_product",
        "product_link", "img_link"
    ]

    for col in text_columns:
        df[col] = df[col].fillna("").astype(str)

    numeric_columns = [
        "display_price", "discount_percentage", "rating", "rating_count"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0.0)

    df["display_price"] = df["display_price"].clip(lower=0)
    df["discount_percentage"] = df["discount_percentage"].clip(0, 100)
    df["rating"] = df["rating"].clip(0, 5)
    df["rating_count"] = df["rating_count"].clip(lower=0)

    return df.reset_index(drop=True)


@st.cache_resource
def load_serialized_model():
    if not os.path.exists(MODEL_FILE):
        return None

    try:
        return joblib.load(MODEL_FILE)
    except Exception:
        return None


def make_product_id(row):
    """Stable ID from name, category and link."""
    key = (
        f"{row.get('product_name', '')}||"
        f"{row.get('category', '')}||"
        f"{row.get('product_link', '')}"
    )
    return uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:16]


# =========================================================
# 5. PERSISTENT CART / ORDER STORAGE (SQLite)
# =========================================================

def get_conn():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS cart (
            user_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            category TEXT,
            price REAL NOT NULL,
            quantity INTEGER NOT NULL,
            img_link TEXT,
            product_link TEXT,
            added_at TEXT NOT NULL,
            PRIMARY KEY (user_id, product_id)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            customer_name TEXT,
            customer_email TEXT,
            customer_phone TEXT,
            customer_address TEXT,
            payment_method TEXT,
            subtotal REAL NOT NULL,
            tax REAL NOT NULL,
            shipping REAL NOT NULL,
            total REAL NOT NULL,
            items_json TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_db()


if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())

USER_ID = st.session_state.user_id

if "last_order" not in st.session_state:
    st.session_state.last_order = None


# ---------- Cart operations ----------

def add_to_cart(row, qty=1):
    pid = make_product_id(row)

    conn = get_conn()
    c = conn.cursor()

    c.execute(
        "SELECT quantity FROM cart WHERE user_id=? AND product_id=?",
        (USER_ID, pid)
    )

    existing = c.fetchone()

    if existing:
        c.execute(
            "UPDATE cart SET quantity=quantity+? "
            "WHERE user_id=? AND product_id=?",
            (qty, USER_ID, pid)
        )
    else:
        c.execute("""
            INSERT INTO cart
            (user_id, product_id, product_name, category, price,
             quantity, img_link, product_link, added_at)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (
            USER_ID,
            pid,
            str(row.get("product_name", "Unnamed Product")),
            str(row.get("category", "")),
            float(row.get("display_price", 0.0)),
            int(qty),
            str(row.get("img_link", "")),
            str(row.get("product_link", "")),
            datetime.now().isoformat(timespec="seconds")
        ))

    conn.commit()
    conn.close()


def get_cart():
    conn = get_conn()

    df = pd.read_sql_query(
        "SELECT * FROM cart WHERE user_id=? ORDER BY added_at DESC",
        conn,
        params=(USER_ID,)
    )

    conn.close()
    return df


def update_cart_qty(product_id, qty):
    conn = get_conn()
    c = conn.cursor()

    if qty <= 0:
        c.execute(
            "DELETE FROM cart WHERE user_id=? AND product_id=?",
            (USER_ID, product_id)
        )
    else:
        c.execute(
            "UPDATE cart SET quantity=? WHERE user_id=? AND product_id=?",
            (int(qty), USER_ID, product_id)
        )

    conn.commit()
    conn.close()


def remove_from_cart(product_id):
    conn = get_conn()
    c = conn.cursor()

    c.execute(
        "DELETE FROM cart WHERE user_id=? AND product_id=?",
        (USER_ID, product_id)
    )

    conn.commit()
    conn.close()


def clear_cart():
    conn = get_conn()
    c = conn.cursor()

    c.execute(
        "DELETE FROM cart WHERE user_id=?",
        (USER_ID,)
    )

    conn.commit()
    conn.close()


def cart_item_count():
    conn = get_conn()
    c = conn.cursor()

    c.execute(
        "SELECT COALESCE(SUM(quantity),0) FROM cart WHERE user_id=?",
        (USER_ID,)
    )

    n = c.fetchone()[0]
    conn.close()

    return int(n)


def cart_totals(df=None):
    if df is None:
        df = get_cart()

    if df.empty:
        return 0.0, 0.0, 0.0, 0.0

    subtotal = float((df["price"] * df["quantity"]).sum())
    tax = round(subtotal * 0.08, 2)
    shipping = 0.0 if subtotal >= 999 else 99.0
    total = round(subtotal + tax + shipping, 2)

    return subtotal, tax, shipping, total


# ---------- Orders ----------

def place_order(
    customer_name,
    customer_email,
    customer_phone,
    customer_address,
    payment_method
):
    cart_df = get_cart()

    if cart_df.empty:
        return None

    subtotal, tax, shipping, total = cart_totals(cart_df)

    order_id = (
        f"SSP-{datetime.now().strftime('%Y%m%d')}-"
        f"{uuid.uuid4().hex[:6].upper()}"
    )

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    items = cart_df.to_dict("records")

    items_json = json.dumps(
        items,
        ensure_ascii=False,
        default=lambda value: (
            value.item() if hasattr(value, "item") else str(value)
        )
    )

    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        INSERT INTO orders
        (order_id, user_id, created_at, customer_name, customer_email,
         customer_phone, customer_address, payment_method,
         subtotal, tax, shipping, total, items_json)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        order_id,
        USER_ID,
        created_at,
        customer_name,
        customer_email,
        customer_phone,
        customer_address,
        payment_method,
        subtotal,
        tax,
        shipping,
        total,
        items_json
    ))

    conn.commit()
    conn.close()

    clear_cart()

    return {
        "order_id": order_id,
        "created_at": created_at,
        "customer_name": customer_name,
        "customer_email": customer_email,
        "customer_phone": customer_phone,
        "customer_address": customer_address,
        "payment_method": payment_method,
        "items": items,
        "subtotal": subtotal,
        "tax": tax,
        "shipping": shipping,
        "total": total
    }


def get_user_orders():
    conn = get_conn()

    df = pd.read_sql_query(
        "SELECT * FROM orders WHERE user_id=? ORDER BY created_at DESC",
        conn,
        params=(USER_ID,)
    )

    conn.close()
    return df


# =========================================================
# 6. INVOICE PDF GENERATOR
# =========================================================

def normalize_order_items(raw_items):
    """Convert current and legacy order JSON formats into item records."""

    if raw_items is None:
        return []

    parsed = raw_items

    if isinstance(raw_items, str):
        try:
            parsed = json.loads(raw_items)
        except (TypeError, ValueError):
            return []

    if isinstance(parsed, pd.DataFrame):
        records = parsed.to_dict("records")

    elif isinstance(parsed, list):
        records = parsed

    elif isinstance(parsed, dict):
        item_fields = {
            "product_name", "name", "price", "quantity", "qty"
        }

        if item_fields.intersection(parsed.keys()):
            records = [parsed]

        elif (
            parsed
            and all(isinstance(v, dict) for v in parsed.values())
            and all(str(k).isdigit() for k in parsed.keys())
        ):
            records = list(parsed.values())

        elif parsed and all(
            isinstance(v, dict) for v in parsed.values()
        ):
            records = pd.DataFrame(parsed).T.to_dict("records")

        else:
            records = []

    else:
        records = []

    normalized = []

    for item in records:
        if not isinstance(item, dict):
            continue

        product_name = item.get(
            "product_name",
            item.get("name", "Product")
        )

        price = item.get(
            "price",
            item.get("display_price", 0)
        )

        quantity = item.get(
            "quantity",
            item.get("qty", 1)
        )

        try:
            price = float(price or 0)
        except (TypeError, ValueError):
            price = 0.0

        try:
            quantity = max(1, int(float(quantity or 1)))
        except (TypeError, ValueError):
            quantity = 1

        normalized.append({
            "product_name": str(product_name or "Product"),
            "price": price,
            "quantity": quantity
        })

    return normalized


def generate_invoice_pdf(order):
    buf = BytesIO()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        title=f"Invoice {order['order_id']}",
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch
    )

    styles = getSampleStyleSheet()
    elems = []

    elems.append(
        Paragraph("<b>ShopSense Pro</b>", styles["Title"])
    )

    elems.append(
        Paragraph("Tax Invoice / Receipt", styles["Heading2"])
    )

    elems.append(Spacer(1, 12))

    meta = [
        ["Order ID:", order["order_id"]],
        ["Date:", order["created_at"]],
        ["Customer:", order["customer_name"]],
        ["Email:", order["customer_email"]],
        ["Phone:", order["customer_phone"]],
        ["Address:", order["customer_address"]],
        ["Payment:", order["payment_method"]]
    ]

    meta_table = Table(
        meta,
        colWidths=[1.2 * inch, 5.5 * inch]
    )

    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
    ]))

    elems.append(meta_table)
    elems.append(Spacer(1, 16))

    data = [[
        "#", "Item", "Price (₹)", "Qty", "Subtotal (₹)"
    ]]

    invoice_items = normalize_order_items(
        order.get("items", [])
    )

    for i, item in enumerate(invoice_items, 1):
        item_price = float(item["price"])
        item_quantity = int(item["quantity"])

        data.append([
            str(i),
            str(item["product_name"])[:60],
            f"{item_price:,.2f}",
            str(item_quantity),
            f"{item_price * item_quantity:,.2f}"
        ])

    if not invoice_items:
        data.append([
            "", "No item details available", "", "", ""
        ])

    data.append([
        "", "", "", "Subtotal", f"{order['subtotal']:,.2f}"
    ])
    data.append([
        "", "", "", "Tax (8%)", f"{order['tax']:,.2f}"
    ])
    data.append([
        "", "", "", "Shipping", f"{order['shipping']:,.2f}"
    ])
    data.append([
        "", "", "", "Total", f"{order['total']:,.2f}"
    ])

    table = Table(
        data,
        colWidths=[
            0.4 * inch,
            3.2 * inch,
            1 * inch,
            0.8 * inch,
            1.2 * inch
        ]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14213D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
        ("BACKGROUND", (0, len(data) - 4), (-1, len(data) - 1),
         colors.HexColor("#F1F5F9")),
        ("FONTNAME", (3, len(data) - 1), (-1, len(data) - 1),
         "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6)
    ]))

    elems.append(table)
    elems.append(Spacer(1, 24))

    elems.append(
        Paragraph(
            "Thank you for shopping with ShopSense Pro!",
            styles["Italic"]
        )
    )

    doc.build(elems)
    buf.seek(0)

    return buf


# =========================================================
# 7. NORMALIZATION
# =========================================================

def calculate_min_max_normalization(series):
    series = pd.to_numeric(
        series, errors="coerce"
    ).fillna(0.0)

    if len(series) == 0:
        return series

    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return pd.Series(0.5, index=series.index)

    return (series - minimum) / (maximum - minimum)


# =========================================================
# 8. HYBRID RECOMMENDATION ALGORITHM
# =========================================================

def executive_recommendation_pipeline(
    category,
    budget,
    min_rating,
    age_group,
    gender,
    search_keyword,
    result_count
):
    df = load_catalog_data()
    model = load_serialized_model()

    if df.empty:
        return pd.DataFrame(), "Product dataset is missing or empty."

    candidates = df.copy()
    candidates["_matrix_index"] = candidates.index

    if category != "All Categories":
        candidates = candidates[
            candidates["category"].str.casefold()
            == category.casefold()
        ]

    if budget is not None:
        candidates = candidates[
            candidates["display_price"] <= float(budget)
        ]

    candidates = candidates[
        candidates["rating"] >= float(min_rating)
    ]

    if candidates.empty:
        return candidates, (
            "No products match all your filters. "
            "Try increasing your budget or lowering the minimum rating."
        )

    profile_query_tokens = []

    if search_keyword and search_keyword.strip():
        profile_query_tokens.append(search_keyword.strip())

    age_keywords = {
        "Adult": (
            "everyday lifestyle useful products electronics home accessories"
        ),
        "Children": (
            "baby kids toy child junior toddler school products"
        ),
        "Middle Age": (
            "professional office grooming smartwatch kitchen device"
        ),
        "Aged (Senior)": (
            "comfort support health traditional clothing easy use"
        )
    }

    gender_keywords = {
        "Male": "men mens male clothing grooming accessories",
        "Female": "women womens female clothing accessories beauty",
        "Unisex / All": ""
    }

    if age_group in age_keywords:
        profile_query_tokens.append(
            age_keywords[age_group]
        )

    if gender in gender_keywords and gender_keywords[gender]:
        profile_query_tokens.append(
            gender_keywords[gender]
        )

    profile_query = " ".join(
        profile_query_tokens
    ).strip()

    candidates["similarity_score"] = 0.5

    if (
        model is not None
        and isinstance(model, dict)
        and "vectorizer" in model
        and "product_vectors" in model
        and profile_query
    ):
        try:
            vectorizer = model["vectorizer"]
            product_vectors = model["product_vectors"]

            target_indices = candidates[
                "_matrix_index"
            ].to_numpy()

            if (
                len(target_indices) > 0
                and target_indices.max() < product_vectors.shape[0]
            ):
                user_vector = vectorizer.transform(
                    [profile_query]
                )

                subset_vectors = product_vectors[
                    target_indices
                ]

                scores = cosine_similarity(
                    user_vector,
                    subset_vectors
                ).ravel()

                candidates["similarity_score"] = scores

        except Exception:
            candidates["similarity_score"] = 0.5

    candidates["norm_rating"] = (
        candidates["rating"] / 5.0
    )

    candidates["norm_discount"] = (
        candidates["discount_percentage"] / 100.0
    )

    candidates["norm_popularity"] = (
        calculate_min_max_normalization(
            np.log1p(candidates["rating_count"])
        )
    )

    candidates["norm_similarity"] = (
        calculate_min_max_normalization(
            candidates["similarity_score"]
        )
    )

    candidates["composite_utility_score"] = (
        candidates["norm_similarity"] * 0.40
        + candidates["norm_rating"] * 0.30
        + candidates["norm_popularity"] * 0.20
        + candidates["norm_discount"] * 0.10
    )

    final_results = candidates.sort_values(
        by="composite_utility_score",
        ascending=False
    )

    return final_results.head(result_count), None


# =========================================================
# 9. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">M.Sc. DATA SCIENCE • DATA ANALYTICS</div>
    <h1>ShopSense Pro</h1>
    <p>
        AI-powered personalized product recommendations with an integrated
        cart, checkout, and instant PDF invoicing.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. CHECK DATASET
# =========================================================

catalog = load_catalog_data()

if catalog.empty:
    st.error(
        "Product dataset is empty or could not be loaded. "
        "Check your datasets folder and combine_clean_data.py."
    )
    st.stop()

total_products = len(catalog)
total_categories = catalog["category"].nunique()
average_rating = catalog["rating"].mean()
average_price = catalog["display_price"].mean()

st.markdown(
    '<div class="section-title">Dashboard Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'A quick summary of your product catalogue.'
    '</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric("Products Available", f"{total_products:,}")
m2.metric("Product Categories", f"{total_categories:,}")
m3.metric("Average Rating", f"{average_rating:.2f} / 5")
m4.metric("Average Price", f"₹{average_price:,.0f}")
m5.metric("Cart Items", f"{cart_item_count():,}")

st.write("")


# =========================================================
# 11. SIDEBAR — SHOP FILTERS + CART SUMMARY
# =========================================================

st.sidebar.markdown("## 🛍️ ShopSense Pro")
st.sidebar.caption("Personalize your shopping experience")
st.sidebar.divider()

st.sidebar.markdown("### 👤 Customer Preferences")

age_group = st.sidebar.selectbox(
    "Age Group",
    ["Adult", "Children", "Middle Age", "Aged (Senior)"]
)

gender = st.sidebar.selectbox(
    "Gender Preference",
    ["Unisex / All", "Male", "Female"]
)

st.sidebar.divider()
st.sidebar.markdown("### 🎯 Product Filters")

categories = sorted(
    value
    for value in catalog["category"].unique().tolist()
    if value.strip()
)

selected_category = st.sidebar.selectbox(
    "Product Category",
    ["All Categories"] + categories
)

max_price_in_data = float(
    catalog["display_price"].max()
)

if max_price_in_data <= 0:
    max_price_in_data = 15000.0

budget_default = min(
    5000.0,
    max_price_in_data
)

budget = st.sidebar.slider(
    "Maximum Budget (₹)",
    min_value=0.0,
    max_value=max_price_in_data,
    value=budget_default,
    step=100.0 if max_price_in_data >= 100 else 1.0
)

min_rating = st.sidebar.slider(
    "Minimum Product Rating",
    min_value=0.0,
    max_value=5.0,
    value=3.0,
    step=0.5
)

result_count = st.sidebar.slider(
    "Number of Recommendations",
    min_value=4,
    max_value=20,
    value=8,
    step=1
)

st.sidebar.divider()
st.sidebar.markdown("### 🧠 Ranking Features")

st.sidebar.markdown("""
- **40%** Preference similarity
- **30%** Product rating
- **20%** Popularity
- **10%** Discount
""")

st.sidebar.caption(
    "The system combines content similarity with product quality "
    "and popularity to rank suitable products."
)

st.sidebar.divider()
st.sidebar.markdown("### 🛒 Your Cart")

_side_sub, _side_tax, _side_ship, _side_total = cart_totals()

st.sidebar.markdown(
    f'<span class="cart-badge">{cart_item_count()} item(s)</span>',
    unsafe_allow_html=True
)

st.sidebar.caption(
    f"Subtotal: ₹{_side_sub:,.2f}"
)

st.sidebar.caption(
    f"Estimated total: ₹{_side_total:,.2f}"
)


# =========================================================
# 12. MAIN TABS — SHOP | CART | ORDERS
# =========================================================

tab_shop, tab_cart, tab_orders = st.tabs([
    "🛍️ Shop & Recommendations",
    "🛒 Cart & Checkout",
    "📜 Order History"
])


# ---------------------------------------------------------
# TAB 1 — SHOP
# ---------------------------------------------------------

with tab_shop:

    current_filters = (
        selected_category,
        budget,
        min_rating,
        age_group,
        gender,
        result_count
    )

    if (
        "previous_filters" in st.session_state
        and st.session_state["previous_filters"] != current_filters
    ):
        st.session_state.pop(
            "shopsense_results",
            None
        )

    st.session_state["previous_filters"] = current_filters

    st.markdown("### Product Recommendations")

    st.caption(
        "Select your filters from the sidebar and get matching products."
    )

    run_recommendations = st.button(
        "Show Recommended Products",
        use_container_width=True,
        key="btn_recommend"
    )

    if run_recommendations:

        results, error_msg = executive_recommendation_pipeline(
            selected_category,
            budget,
            min_rating,
            age_group,
            gender,
            "",
            result_count
        )

        if error_msg:
            st.session_state.pop(
                "shopsense_results",
                None
            )
            st.warning(error_msg)

        else:
            st.session_state["shopsense_results"] = results

    if "shopsense_results" in st.session_state:

        results = st.session_state["shopsense_results"]

        st.divider()

        st.markdown(
            '<div class="section-title">✨ Recommended For You</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">'
            'Products ranked by the hybrid recommendation algorithm.'
            '</div>',
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Matching Products",
            f"{len(results):,}"
        )

        r2.metric(
            "Average Product Rating",
            f"{results['rating'].mean():.2f} / 5"
        )

        r3.metric(
            "Average Recommendation Score",
            f"{results['composite_utility_score'].mean():.3f}"
        )

        st.write("")

        product_columns = st.columns(3)

        for position, (_, row) in enumerate(results.iterrows()):

            with product_columns[position % 3]:

                with st.container(border=True):

                    image_url = str(
                        row.get("img_link", "")
                    ).strip()

                    if image_url.startswith(("http://", "https://")):
                        try:
                            st.image(
                                image_url,
                                use_container_width=True
                            )
                        except Exception:
                            st.markdown("🛍️")

                    product_name = html.escape(
                        str(row.get(
                            "product_name",
                            "Unnamed Product"
                        ))
                    )

                    category_name = html.escape(
                        str(row.get(
                            "category",
                            "Uncategorized"
                        ))
                    )

                    st.markdown(
                        f"**{position + 1}. {product_name}**"
                    )

                    st.caption(category_name)

                    score = float(
                        row["composite_utility_score"]
                    )

                    st.markdown(
                        f'<span class="score-pill">'
                        f'AI Match Score: {score:.3f}</span>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="price-text">'
                        f'₹{float(row["display_price"]):,.2f}</div>',
                        unsafe_allow_html=True
                    )

                    discount = float(
                        row["discount_percentage"]
                    )

                    if discount > 0:
                        st.markdown(
                            f"**{discount:.0f}% OFF**",
                            help="Discount listed in the dataset"
                        )

                    rating = float(row["rating"])
                    rating_count = int(row["rating_count"])

                    st.write(f"⭐ {rating:.1f} / 5")
                    st.caption(f"{rating_count:,} ratings")

                    description = str(
                        row.get("about_product", "")
                    ).strip()

                    if description:
                        if len(description) > 180:
                            description = (
                                description[:180].rstrip() + "..."
                            )

                        st.write(description)

                    product_link = str(
                        row.get("product_link", "")
                    ).strip()

                    if product_link.startswith(("http://", "https://")):
                        st.link_button(
                            "View Product ↗",
                            product_link,
                            use_container_width=True
                        )

                    # Add to cart

                    pid = make_product_id(row)
                    qty_key = f"qty_{pid}"

                    if qty_key not in st.session_state:
                        st.session_state[qty_key] = 1

                    qcol, bcol = st.columns([1, 2])

                    with qcol:
                        st.number_input(
                            "Qty",
                            min_value=1,
                            max_value=20,
                            step=1,
                            key=qty_key,
                            label_visibility="collapsed"
                        )

                    with bcol:
                        if st.button(
                            "🛒 Add to Cart",
                            key=f"add_{pid}",
                            use_container_width=True
                        ):
                            add_to_cart(
                                row,
                                int(st.session_state[qty_key])
                            )

                            st.success(
                                f"Added {product_name} to cart."
                            )

                            st.rerun()

        st.caption(
            "Note: The AI Match Score is a normalized ranking score "
            "generated by this project. It is not a probability that "
            "a customer will buy the product."
        )


# ---------------------------------------------------------
# TAB 2 — CART & CHECKOUT
# ---------------------------------------------------------

with tab_cart:

    st.markdown(
        '<div class="section-title">🛒 Your Shopping Cart</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Adjust quantities, remove items, and proceed to billing.'
        '</div>',
        unsafe_allow_html=True
    )

    cart_df = get_cart()

    if cart_df.empty:

        st.info(
            "Your cart is empty. Add products from the Shop tab."
        )

    else:

        # Cart line items

        for _, item in cart_df.iterrows():

            with st.container(border=True):

                cimg, cinfo, cqty, cprice, cact = st.columns(
                    [1, 4, 1.2, 1.4, 1.2]
                )

                with cimg:

                    img = str(
                        item["img_link"]
                    ).strip()

                    if img.startswith(("http://", "https://")):
                        try:
                            st.image(
                                img,
                                use_container_width=True
                            )
                        except Exception:
                            st.markdown("🛍️")
                    else:
                        st.markdown("🛍️")

                with cinfo:

                    st.markdown(
                        f"**{html.escape(str(item['product_name']))}**"
                    )

                    st.caption(
                        html.escape(str(item["category"]))
                    )

                with cqty:

                    new_qty = st.number_input(
                        "Qty",
                        min_value=1,
                        max_value=99,
                        value=int(item["quantity"]),
                        step=1,
                        key=f"cart_qty_{item['product_id']}",
                        label_visibility="collapsed"
                    )

                    if new_qty != int(item["quantity"]):
                        update_cart_qty(
                            item["product_id"],
                            new_qty
                        )
                        st.rerun()

                with cprice:

                    line_total = (
                        float(item["price"])
                        * int(item["quantity"])
                    )

                    st.markdown(
                        f'<div class="price-text">'
                        f'₹{line_total:,.2f}</div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        f"₹{float(item['price']):,.2f} each"
                    )

                with cact:

                    if st.button(
                        "🗑️ Remove",
                        key=f"rm_{item['product_id']}",
                        use_container_width=True
                    ):
                        remove_from_cart(
                            item["product_id"]
                        )
                        st.rerun()

        st.divider()

        subtotal, tax, shipping, total = cart_totals(
            cart_df
        )

        # Order summary

        sc1, sc2, sc3, sc4 = st.columns(4)

        sc1.metric("Subtotal", f"₹{subtotal:,.2f}")
        sc2.metric("Tax (8%)", f"₹{tax:,.2f}")
        sc3.metric("Shipping", f"₹{shipping:,.2f}")
        sc4.metric("Total", f"₹{total:,.2f}")

        if subtotal < 999:
            st.caption(
                f"Add ₹{999 - subtotal:,.2f} more to unlock free shipping."
            )

        st.divider()
        st.markdown("### 🧾 Billing Details")

        with st.form(
            "checkout_form",
            clear_on_submit=False
        ):

            fc1, fc2 = st.columns(2)

            with fc1:

                name = st.text_input(
                    "Full Name *",
                    placeholder="Jane Doe"
                )

                email = st.text_input(
                    "Email *",
                    placeholder="jane@example.com"
                )

            with fc2:

                phone = st.text_input(
                    "Phone (10 digits) *",
                    placeholder="9876543210",
                    max_chars=10
                )

                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Credit / Debit Card",
                        "UPI",
                        "Net Banking",
                        "Cash on Delivery"
                    ]
                )

            address = st.text_area(
                "Shipping Address *",
                placeholder="House no, street, city, state, PIN"
            )

            cc1, cc2 = st.columns(2)

            with cc1:
                submit = st.form_submit_button(
                    "✅ Place Order",
                    use_container_width=True
                )

            with cc2:
                clear = st.form_submit_button(
                    "🧹 Clear Cart",
                    use_container_width=True
                )

            if clear:
                clear_cart()
                st.rerun()

            if submit:

                errors = []

                if not name.strip():
                    errors.append("Full Name is required.")

                if not email.strip() or "@" not in email:
                    errors.append("A valid Email is required.")

                if not phone.strip():
                    errors.append("Phone is required.")

                elif not phone.strip().isdigit():
                    errors.append("Phone must contain numbers only.")

                elif len(phone.strip()) != 10:
                    errors.append("Phone must be exactly 10 digits.")

                if not address.strip():
                    errors.append("Shipping Address is required.")

                if errors:
                    for error in errors:
                        st.error(error)

                else:

                    order = place_order(
                        name.strip(),
                        email.strip(),
                        phone.strip(),
                        address.strip(),
                        payment_method
                    )

                    if order is None:
                        st.error(
                            "Cart is empty — cannot place order."
                        )

                    else:

                        st.session_state.last_order = order

                        st.success(
                            f"Order placed successfully! "
                            f"Order ID: {order['order_id']}"
                        )

                        st.rerun()

        # Post-purchase invoice download

        if st.session_state.last_order is not None:

            order = st.session_state.last_order

            st.divider()
            st.markdown("### 🎉 Thank you for your order!")

            st.write(
                f"**Order ID:** {order['order_id']}"
            )

            st.write(
                f"**Placed on:** {order['created_at']}"
            )

            st.write(
                f"**Total paid:** ₹{order['total']:,.2f}"
            )

            pdf_buf = generate_invoice_pdf(order)

            st.download_button(
                "⬇️ Download Invoice (PDF)",
                data=pdf_buf,
                file_name=f"Invoice_{order['order_id']}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

            if st.button(
                "Start a new order",
                use_container_width=True
            ):
                st.session_state.last_order = None
                st.rerun()


# ---------------------------------------------------------
# TAB 3 — ORDER HISTORY
# ---------------------------------------------------------

with tab_orders:

    st.markdown(
        '<div class="section-title">📜 Order History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'All orders placed in this session (persisted in the local database).'
        '</div>',
        unsafe_allow_html=True
    )

    orders_df = get_user_orders()

    if orders_df.empty:

        st.info(
            "You haven't placed any orders yet."
        )

    else:

        for _, o in orders_df.iterrows():

            with st.container(border=True):

                h1, h2, h3 = st.columns([3, 2, 2])

                with h1:
                    st.markdown(
                        f"**Order {o['order_id']}**"
                    )
                    st.caption(o["created_at"])

                with h2:
                    st.write(
                        f"Payment: {o['payment_method']}"
                    )
                    st.caption(
                        f"Customer: {o['customer_name']}"
                    )

                with h3:
                    st.markdown(
                        f'<div class="price-text">'
                        f'₹{float(o["total"]):,.2f}</div>',
                        unsafe_allow_html=True
                    )

                # Convert current and legacy JSON formats.

                items_list = normalize_order_items(
                    o["items_json"]
                )

                if items_list:

                    items_df = pd.DataFrame(items_list)[
                        ["product_name", "price", "quantity"]
                    ]

                    items_df.columns = [
                        "Item",
                        "Price (₹)",
                        "Qty"
                    ]

                    st.dataframe(
                        items_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.caption(
                        "Item details unavailable for this older order."
                    )

                # Regenerate invoice

                try:

                    order_dict = {
                        "order_id": o["order_id"],
                        "created_at": o["created_at"],
                        "customer_name": o["customer_name"],
                        "customer_email": o["customer_email"],
                        "customer_phone": o["customer_phone"],
                        "customer_address": o["customer_address"],
                        "payment_method": o["payment_method"],
                        "items": items_list,
                        "subtotal": float(o["subtotal"]),
                        "tax": float(o["tax"]),
                        "shipping": float(o["shipping"]),
                        "total": float(o["total"])
                    }

                    pdf_buf = generate_invoice_pdf(
                        order_dict
                    )

                    st.download_button(
                        "⬇️ Download Invoice (PDF)",
                        data=pdf_buf,
                        file_name=f"Invoice_{o['order_id']}.pdf",
                        mime="application/pdf",
                        key=f"inv_{o['order_id']}"
                    )

                except Exception as e:
                    st.error(
                        f"Invoice could not be generated: {e}"
                    )


# =========================================================
# 13. EXPLAIN THE RECOMMENDATION SYSTEM
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">How ShopSense Pro Works</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'The main stages of the pipeline.'
    '</div>',
    unsafe_allow_html=True
)

info1, info2, info3 = st.columns(3)

with info1:

    st.markdown("""
    <div class="info-panel">
        <h4>01 · User Preferences</h4>
        <p>
            Category, budget, rating, age group and gender preference
            define the user's product requirements.
        </p>
    </div>
    """, unsafe_allow_html=True)

with info2:

    st.markdown("""
    <div class="info-panel">
        <h4>02 · Similarity Analysis</h4>
        <p>
            The saved vectorizer and product vectors help estimate
            content similarity between the search profile and products.
        </p>
    </div>
    """, unsafe_allow_html=True)

with info3:

    st.markdown("""
    <div class="info-panel">
        <h4>03 · Hybrid Ranking</h4>
        <p>
            Similarity, rating, popularity and discount are combined
            into a utility score to rank the final recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    ShopSense Pro · AI-Based Personalized Product Recommendation System<br>
    M.Sc. Data Science
</div>
""", unsafe_allow_html=True)
