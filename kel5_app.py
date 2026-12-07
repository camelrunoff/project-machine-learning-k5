from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

RANDOM_STATE = 42

st.set_page_config(
    page_title="Klasifikasi Kualitas Wine - Kelompok 5",
    page_icon="🍷",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #881337 0%, #be185d 52%, #6d28d9 100%);
    padding: 2rem 2.2rem;
    border-radius: 16px;
    color: #ffffff;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(136, 19, 55, 0.25);
}
.hero-banner h1 {
    margin: 0 0 0.5rem 0;
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff;
}
.hero-banner p {
    margin: 0;
    font-size: 1.05rem;
    color: rgba(255, 255, 255, 0.92);
}
.kpi-card {
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-left: 4px solid #be185d;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    background: rgba(148, 163, 184, 0.06);
    margin-bottom: 0.75rem;
}
.kpi-label {
    font-size: 0.85rem;
    opacity: 0.8;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.15;
}
.kpi-delta {
    font-size: 0.82rem;
    margin-top: 0.35rem;
    color: #10b981;
    font-weight: 600;
}
.callout-box {
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    background: rgba(148, 163, 184, 0.06);
    margin: 1rem 0;
}
.callout-title {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    opacity: 0.75;
    margin-bottom: 0.35rem;
}
.step-card {
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    background: rgba(148, 163, 184, 0.05);
    min-height: 138px;
    margin-bottom: 0.75rem;
}
.step-card h4 {
    margin: 0 0 0.45rem 0;
    font-size: 1rem;
    font-weight: 700;
}
.step-card p {
    margin: 0;
    font-size: 0.88rem;
    opacity: 0.85;
    line-height: 1.45;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FITUR_KIMIA = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


# ==============================================================================
# PEMUATAN DATA & PELATIHAN MODEL (CACHED)
# ==============================================================================
@st.cache_data
def muat_data():
    base_dir = Path(__file__).resolve().parent
    kandidat_path = [
        base_dir / "wine-quality-white-and-red.csv",
        base_dir.parent / "wine-quality-white-and-red.csv",
        Path(r"C:/Document Saya/wine-quality-white-and-red.csv"),
        Path("wine-quality-white-and-red.csv"),
    ]
    csv_path = next((p for p in kandidat_path if p.exists()), None)
    if csv_path is None:
        st.error(
            "File 'wine-quality-white-and-red.csv' tidak ditemukan di folder aplikasi maupun folder induknya."
        )
        st.stop()

    df_raw = pd.read_csv(csv_path)
    df = df_raw.copy()
    df["target"] = (df["quality"] >= 6).astype(int)
    df["Status Kualitas"] = df["target"].map({0: "Kurang Baik (<=5)", 1: "Baik (>=6)"})
    df["Tipe Wine"] = df["type"].map({"white": "White Wine (Putih)", "red": "Red Wine (Merah)"}).fillna(df["type"])
    df["residual_sugar_log1p"] = np.log1p(df["residual sugar"])

    median_density = df["density"].median()
    df["Zona Density"] = np.where(
        df["density"] <= median_density,
        "Density Rendah (<= Median)",
        "Density Tinggi (> Median)",
    )
    return df, str(csv_path)


@st.cache_resource
def latih_semua_model(use_pca: bool = True, drop_duplikat: bool = True, include_lr: bool = True):
    df_raw, _ = muat_data()
    df_work = df_raw.drop_duplicates(subset=["type"] + FITUR_KIMIA + ["quality"]).copy() if drop_duplikat else df_raw.copy()

    X = df_work[FITUR_KIMIA]
    y = df_work["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[("num", num_transformer, FITUR_KIMIA)],
        remainder="drop",
    )

    imbalance_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    if HAS_XGB:
        xgb_clf = XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            scale_pos_weight=imbalance_ratio,
        )
        xgb_label = "XGBoost (Gradient Boosting)"
    else:
        xgb_clf = GradientBoostingClassifier(random_state=RANDOM_STATE)
        xgb_label = "Gradient Boosting (Fallback XGBoost)"

    kandidat_model = {
        "Random Forest (Tree Ensemble)": RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight="balanced"
        ),
        xgb_label: xgb_clf,
    }
    if include_lr:
        kandidat_model["Logistic Regression (Baseline)"] = LogisticRegression(
            random_state=RANDOM_STATE, class_weight="balanced", max_iter=1000
        )

    trained_pipes = {}
    hasil_evaluasi = []
    roc_data = {}

    for nama, clf in kandidat_model.items():
        steps = [("prep", clone(preprocessor))]
        if use_pca:
            steps.append(("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)))
        steps.append(("clf", clone(clf)))

        pipe = Pipeline(steps)
        pipe.fit(X_train, y_train)
        trained_pipes[nama] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        hasil_evaluasi.append({
            "Algoritma": nama,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "y_pred": y_pred,
            "y_prob": y_prob,
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[nama] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    # Latih juga PCA standalone untuk Scree Plot & Feature Importance RF tanpa PCA
    pca_pipe = Pipeline([
        ("prep", clone(preprocessor)),
        ("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)),
    ])
    pca_pipe.fit(X_train)

    rf_no_pca = Pipeline([
        ("prep", clone(preprocessor)),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
    ])
    rf_no_pca.fit(X_train, y_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pipes": trained_pipes,
        "eval": hasil_evaluasi,
        "roc": roc_data,
        "pca_engine": pca_pipe.named_steps["pca"],
        "rf_no_pca": rf_no_pca.named_steps["clf"],
        "imbalance_ratio": imbalance_ratio,
        "n_total": len(df_work),
    }


df, lokasi_csv = muat_data()
df_bersih = df.drop_duplicates(subset=["type"] + FITUR_KIMIA + ["quality"]).copy()
jumlah_duplikat = len(df) - len(df_bersih)

# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
def page_beranda():
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Klasifikasi Kualitas Wine (Wine Quality)</h1>
            <p>Optimasi, EDA, PCA, dan Perbandingan Algoritma pada dataset Wine Quality (White &amp; Red): Kurang Baik (&le;5) vs Baik (&ge;6)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Kelompok 5: Muhamad Alfikri Ardhana (255211400611) & Rekan | Teknik Informatika, Universitas Pamulang")

    n_sampel = len(df)
    n_baik = int((df["target"] == 1).sum())
    n_kurang = int((df["target"] == 0).sum())
    rasio_kelas = n_baik / n_kurang if n_kurang else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Sampel wine</div><div class="kpi-value">{n_sampel:,}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Fitur kimia</div><div class="kpi-value">{len(FITUR_KIMIA)}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Baris duplikat</div><div class="kpi-value">{jumlah_duplikat:,}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Rasio baik : kurang</div><div class="kpi-value">{rasio_kelas:.2f} : 1</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Tentang proyek")
    st.write(
        "Aplikasi ini merangkum eksperimen klasifikasi kualitas wine menggunakan dataset Wine Quality "
        "(gabungan White Wine dan Red Wine). Alurnya mencakup pemeriksaan data awal, pembersihan 1.177 baris duplikat, "
        "eksplorasi distribusi data (ketimpangan kelas, skewness residual sugar, dan outlier alkohol), "
        "reduksi dimensi dengan PCA, tuning Grid Search pada Random Forest, serta perbandingan Random Forest vs XGBoost. "
        "Di bagian akhir tersedia simulasi prediksi untuk satu sampel maupun batch CSV."
    )

    st.markdown(
        """
        <div class="callout-box">
            <div class="callout-title">Catatan Data</div>
            Dataset Wine Quality memiliki 1.177 baris duplikat yang bisa menyebabkan kebocoran data 27,1% jika tidak dihapus.
            Selain itu, distribusi kelasnya tidak seimbang (63,3% Baik vs 36,7% Kurang Baik), fitur <code>residual sugar</code>
            memiliki skewness 1,435, dan sampel dengan <code>alcohol</code> &gt;14,0% vol justru didominasi kelas Baik (66,7%).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Alur website")
    alur = [
        ("1. Dataset", "Ringkasan 6.497 sampel Wine Quality (White & Red), 11 fitur kimia, dan pengecekan duplikat."),
        ("2. EDA", "Distribusi kelas, perubahan skewness residual sugar (1,435 ke 0,415), dan sebaran outlier alkohol."),
        ("3. Preprocessing", "Hapus 1.177 duplikat menjadi 5.320 baris unik, split 80/20 stratified, dan pipeline tanpa leakage."),
        ("4. PCA", "Kompresi 11 fitur kimia menjadi 8 komponen utama dengan 94,46% varians kumulatif."),
        ("5. Optimasi", "Grid Search 5-fold (90 fits) untuk Random Forest serta pembobotan class_weight dan scale_pos_weight."),
        ("6. Modelling", "Perbandingan Random Forest vs XGBoost lengkap dengan Confusion Matrix dan kurva ROC."),
        ("7. Prediksi", "Simulasi prediksi kualitas untuk satu sampel wine dan prediksi massal dari file CSV."),
        ("8. Kesimpulan", "Rangkuman hasil eksperimen Pekan 1-5, batasan metode, dan ide pengembangan berikutnya."),
    ]
    for row_start in range(0, 8, 4):
        cols = st.columns(4)
        for idx, col in enumerate(cols):
            judul, desk = alur[row_start + idx]
            with col:
                st.markdown(
                    f'<div class="step-card"><h4>{judul}</h4><p>{desk}</p></div>',
                    unsafe_allow_html=True,
                )

    st.subheader("Hasil utama")
    res_pca = latih_semua_model(use_pca=True, drop_duplikat=True, include_lr=True)
    res_nopca = latih_semua_model(use_pca=False, drop_duplikat=True, include_lr=False)
    df_eval_pca = pd.DataFrame(res_pca["eval"]).set_index("Algoritma")
    df_eval_nopca = pd.DataFrame(res_nopca["eval"]).set_index("Algoritma")

    xgb_name = [n for n in df_eval_pca.index if "XGBoost" in n or "Gradient" in n][0]
    acc_xgb = df_eval_pca.loc[xgb_name, "Accuracy"]
    acc_lr = df_eval_pca.loc["Logistic Regression (Baseline)", "Accuracy"]
    f1_rf = df_eval_pca.loc["Random Forest (Tree Ensemble)", "F1-Score"]
    auc_rf = df_eval_pca.loc["Random Forest (Tree Ensemble)", "ROC-AUC"]
    acc_rf_nopca = df_eval_nopca.loc["Random Forest (Tree Ensemble)", "Accuracy"]
    auc_rf_nopca = df_eval_nopca.loc["Random Forest (Tree Ensemble)", "ROC-AUC"]

    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Accuracy XGBoost (PCA 90%)</div>'
            f'<div class="kpi-value">{acc_xgb:.4f}</div>'
            f'<div class="kpi-delta">↑ +{(acc_xgb - acc_lr)*100:.2f} poin vs Logistic Regression</div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">F1-Score Random Forest (PCA 90%)</div>'
            f'<div class="kpi-value">{f1_rf:.4f}</div>'
            f'<div class="kpi-delta">ROC-AUC: {auc_rf:.4f} (Recall tinggi)</div></div>',
            unsafe_allow_html=True,
        )
    with h3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Accuracy Random Forest (Tanpa PCA)</div>'
            f'<div class="kpi-value">{acc_rf_nopca:.4f}</div>'
            f'<div class="kpi-delta">ROC-AUC: {auc_rf_nopca:.4f} (11 fitur asli)</div></div>',
            unsafe_allow_html=True,
        )

    st.warning("Aplikasi ini dibuat untuk tugas praktikum Machine Learning, bukan sebagai alat uji mutu industri.")


# ==============================================================================
# HALAMAN 2: TENTANG DATASET
# ==============================================================================
def page_tentang_dataset():
    st.title("Tentang Dataset")
    st.caption("Sumber: UCI Machine Learning Repository, Wine Quality White & Red (`wine-quality-white-and-red.csv`)")

    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Kamus Kolom", "Lihat Data", "Kualitas Data"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris Mentah", f"{len(df):,}")
        c2.metric("Fitur Kimia", f"{len(FITUR_KIMIA)}")
        c3.metric("Wine Baik (>=6)", f"{int((df['target']==1).sum()):,}", f"{df['target'].mean()*100:.1f}%")
        c4.metric("Baris Duplikat", f"{jumlah_duplikat:,}", f"Sisa unik: {len(df_bersih):,}")

        st.markdown(
            """
            - Klasifikasi biner (*supervised learning*) dari skor kualitas sensorik 3-9.
            - Kolom `target` bernilai `1` untuk Wine Baik (`quality >= 6`) dan `0` untuk Kurang Baik (`quality <= 5`).
            - Dataset terdiri dari 4.898 White Wine (75,4%) dan 1.599 Red Wine (24,6%).
            - Karena proporsi kelas tidak seimbang, evaluasi tidak cukup melihat Accuracy saja; F1-Score, Recall, dan ROC-AUC ikut dipantau.
            """
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Distribusi Skor Kualitas Asli (3–9)**")
            st.bar_chart(df["quality"].value_counts().sort_index())
        with col_b:
            st.write("**Proporsi Target Biner**")
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            counts = df["Status Kualitas"].value_counts()
            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#be185d", "#475569"],
                wedgeprops=dict(width=0.45),
            )
            ax.set_title("Proporsi Kelas Baik vs Kurang Baik")
            st.pyplot(fig)

    with tab2:
        kamus = pd.DataFrame([
            ("type", "object", "Jenis wine: white (putih) atau red (merah)"),
            ("fixed acidity", "float64", "Asam tetap (asam tartarat, g/dm³)"),
            ("volatile acidity", "float64", "Asam asetat mudah menguap (g/dm³)"),
            ("citric acid", "float64", "Asam sitrat pemberi kesegaran (g/dm³)"),
            ("residual sugar", "float64", "Sisa gula setelah fermentasi (g/dm³), skewness 1,435"),
            ("chlorides", "float64", "Kadar garam natrium klorida (g/dm³)"),
            ("free sulfur dioxide", "float64", "SO2 bebas pencegah oksidasi (mg/dm³)"),
            ("total sulfur dioxide", "float64", "Total SO2 bebas dan terikat (mg/dm³)"),
            ("density", "float64", "Massa jenis cairan (g/cm³)"),
            ("pH", "float64", "Derajat keasaman larutan (skala 0-14)"),
            ("sulphates", "float64", "Kadar kalium sulfat (g/dm³)"),
            ("alcohol", "float64", "Kadar alkohol (% vol), fitur paling berpengaruh"),
            ("quality", "int64", "Skor kualitas sensorik (3-9)"),
        ], columns=["Kolom", "Tipe Data", "Keterangan"])
        st.dataframe(kamus, hide_index=True)

    with tab3:
        tampilkan_unik = st.checkbox("Tampilkan data bersih tanpa duplikat (5.320 baris)", value=False)
        df_view = df_bersih if tampilkan_unik else df
        st.dataframe(df_view.head(200))

    with tab4:
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            st.write("**Audit Missing Values**")
            null_df = df.isnull().sum().reset_index()
            null_df.columns = ["Kolom", "Jumlah Kosong"]
            st.dataframe(null_df, hide_index=True)
        with col_q2:
            st.write("**Statistik Deskriptif (11 Fitur + Quality)**")
            st.dataframe(df[FITUR_KIMIA + ["quality"]].describe().T.round(3))


# ==============================================================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ==============================================================================
def page_eda():
    st.title("Eksplorasi Data (EDA)")
    st.write(
        "Visualisasi pola utama dari Bagian 5 `GABUNGAN.ipynb`: "
        "ketimpangan kelas, skewness positif pada residual sugar, outlier alkohol, dan perbedaan subpopulasi density."
    )

    with st.expander("Filter Eksplorasi Interaktif", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            pilihan_kualitas = ["Semua Kualitas", "Baik (Quality >= 6)", "Kurang Baik (Quality <= 5)"] + [
                f"Skor {q}" for q in sorted(df["quality"].unique())
            ]
            filter_kualitas = st.selectbox("Filter Kualitas", pilihan_kualitas)
        with f2:
            filter_tipe = st.selectbox("Tipe Wine", ["Semua"] + sorted(df["Tipe Wine"].unique().tolist()))
        with f3:
            alc_min, alc_max = float(df["alcohol"].min()), float(df["alcohol"].max())
            rentang_alkohol = st.slider("Rentang Alkohol (% vol)", alc_min, alc_max, (alc_min, alc_max), step=0.1)
        with f4:
            sug_min, sug_max = float(df["residual sugar"].min()), float(df["residual sugar"].max())
            rentang_sugar = st.slider("Rentang Residual Sugar", sug_min, sug_max, (sug_min, sug_max), step=0.5)

    pakai_bersih = st.checkbox("Gunakan Data Bersih Tanpa Duplikat (5.320 sampel)", value=False)
    df_src = df_bersih if pakai_bersih else df
    data = df_src[
        df_src["alcohol"].between(*rentang_alkohol)
        & df_src["residual sugar"].between(*rentang_sugar)
    ]
    if filter_kualitas == "Baik (Quality >= 6)":
        data = data[data["target"] == 1]
    elif filter_kualitas == "Kurang Baik (Quality <= 5)":
        data = data[data["target"] == 0]
    elif filter_kualitas.startswith("Skor "):
        data = data[data["quality"] == int(filter_kualitas.replace("Skor ", ""))]
    if filter_tipe != "Semua":
        data = data[data["Tipe Wine"] == filter_tipe]

    if data.empty:
        st.warning("Tidak ada sampel yang cocok dengan kombinasi filter.")
        st.stop()

    q1_a, q3_a = df["alcohol"].quantile(0.25), df["alcohol"].quantile(0.75)
    upper_alc = q3_a + 1.5 * (q3_a - q1_a)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sampel", f"{len(data):,}", f"{len(data) - len(df_src):+,} vs populasi")
    prop_sub = data["target"].mean() * 100
    prop_pop = df_src["target"].mean() * 100
    m2.metric("Proporsi Baik (>=6)", f"{prop_sub:.1f}%", f"{prop_sub - prop_pop:+.1f}% vs populasi")
    m3.metric("Rata-rata Alkohol", f"{data['alcohol'].mean():.2f}%", f"{data['alcohol'].mean() - df_src['alcohol'].mean():+.2f}%")
    skew_raw = data["residual sugar"].skew() if len(data) > 2 else 0.0
    skew_log = data["residual_sugar_log1p"].skew() if len(data) > 2 else 0.0
    m4.metric("Skewness Sugar (Asli -> Log1p)", f"{skew_raw:.3f} → {skew_log:.3f}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.write("**1. Scatter Plot Alkohol vs Residual Sugar**")
        st.caption(
            f"Batas atas IQR Alkohol = {upper_alc:.2f}% vol. Sampel di atas 14,0% vol (outlier) memiliki proporsi kelas Baik 66,7%, lebih tinggi dari populasi 63,3%."
        )
        st.scatter_chart(data, x="alcohol", y="residual sugar", color="Status Kualitas")

    with kanan:
        st.write("**2. Rata-rata Alkohol berdasarkan Zona Density**")
        st.caption("Subgrup Density Rendah memiliki rata-rata alkohol lebih tinggi dibanding Density Tinggi (p-value mendekati 0).")
        st.bar_chart(data.groupby("Zona Density")["alcohol"].mean())

    st.write("**3. Transformasi Skewness Residual Sugar: Asli vs Log1p**")
    col_r, col_l = st.columns(2)
    with col_r:
        st.write(f"Sebelum (`residual sugar` asli, Skew = {skew_raw:.3f})")
        st.bar_chart(data["residual sugar"].floordiv(2).mul(2).value_counts().sort_index())
    with col_l:
        st.write(f"Sesudah (`np.log1p`, Skew = {skew_log:.3f})")
        st.bar_chart(data["residual_sugar_log1p"].round(1).value_counts().sort_index())


# ==============================================================================
# HALAMAN 4: PREPROCESSING
# ==============================================================================
def page_preprocessing():
    st.title("Preprocessing & Pencegahan Data Leakage")
    st.write("Tahap pembersihan data dan pemisahan latih-uji sesuai Bagian 5 & 6 `GABUNGAN.ipynb`.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Duplikat Dihapus", f"{jumlah_duplikat:,} baris", "Dari 6.497 → 5.320")
    c2.metric("Kebocoran Jika Tidak Dihapus", "27,1%", "352 / 1.300 baris uji kembar")
    c3.metric("Split Stratified (80/20)", "4.256 / 1.064", "Proporsi Baik: 62,6% konsisten")

    st.markdown(
        """
        ### Urutan Preprocessing
        1. Hapus 1.177 baris duplikat dengan `drop_duplicates` sebelum `train_test_split` agar data uji tidak bocor dari data latih.
        2. Konversi skor `quality >= 6` menjadi kelas `1` (Baik) dan `<= 5` menjadi kelas `0` (Kurang Baik).
        3. Bagi dataset menjadi 80% data latih (4.256 baris) dan 20% data uji (1.064 baris) memakai `stratify=y` dan `random_state=42`.
        4. Jalankan `SimpleImputer(strategy='median')` dan `StandardScaler()` di dalam Pipeline yang di-`fit` hanya pada `X_train`, lalu diterapkan ke `X_test`.
        """
    )

    st.subheader("Bukti Uji Multikolinearitas (VIF) & Seleksi Fitur")
    tab_vif, tab_sel = st.tabs(["Uji VIF (5 Fitur Utama)", "Pearson vs Spearman vs Mutual Info"])
    with tab_vif:
        vif_df = pd.DataFrame({
            "Fitur": ["free sulfur dioxide", "total sulfur dioxide", "density", "alcohol", "pH"],
            "VIF Sebelum Scaling": [2.0866, 2.2926, 2.0003, 2.1580, 1.0743],
            "VIF Sesudah StandardScaler": [2.0866, 2.2926, 2.0003, 2.1580, 1.0743],
            "Keterangan": ["Aman (<5)", "Aman (<5)", "Aman (<5)", "Aman (<5)", "Aman (<5)"],
        })
        st.dataframe(vif_df, hide_index=True)
    with tab_sel:
        sel_df = pd.DataFrame({
            "Fitur": ["alcohol", "density", "total sulfur dioxide", "free sulfur dioxide", "pH"],
            "Pearson (Linear)": [0.3947, 0.2689, 0.0476, 0.0448, 0.0188],
            "Spearman (Monotonik)": [0.3958, 0.2781, 0.0520, 0.0755, 0.0270],
            "Mutual Info (Non-Linear)": [0.0953, 0.0810, 0.0172, 0.0210, 0.0000],
        })
        st.dataframe(sel_df, hide_index=True)


# ==============================================================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# ==============================================================================
def page_pca():
    st.title("Reduksi Dimensi (Principal Component Analysis)")
    res = latih_semua_model(use_pca=True, drop_duplikat=True, include_lr=True)
    pca_engine = res["pca_engine"]
    ind_var = pca_engine.explained_variance_ratio_
    cum_var = np.cumsum(ind_var)

    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur Kimia Awal", f"{len(FITUR_KIMIA)} fitur")
    c2.metric("Komponen PCA Terpilih (>=90%)", f"{pca_engine.n_components_} komponen")
    c3.metric("Total Varians Terjaga", f"{cum_var[-1]*100:.2f}%")

    st.write("**Scree Plot: Kompresi Fitur Kimiawi Wine Quality**")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pc_range = range(1, len(ind_var) + 1)
    ax.bar(pc_range, ind_var, alpha=0.65, label="Individual Explained Variance", color="#be185d")
    ax.step(pc_range, cum_var, where="mid", label="Cumulative Explained Variance", color="#1d4ed8", linewidth=2.2)
    ax.axhline(y=0.90, color="#64748b", linestyle="--", label="Target Cutoff 90%")
    ax.set_xlabel("Indeks Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_xticks(list(pc_range))
    ax.legend(loc="center right")
    ax.grid(axis="y", linestyle=":")
    st.pyplot(fig)

    df_var = pd.DataFrame({
        "Komponen": [f"PC{i}" for i in pc_range],
        "Varians Individu": np.round(ind_var, 4),
        "Varians Kumulatif": np.round(cum_var, 4),
    })
    st.dataframe(df_var, hide_index=True)


# ==============================================================================
# HALAMAN 6: TEKNIK OPTIMASI (GRID SEARCH)
# ==============================================================================
def page_optimasi():
    st.title("Teknik Optimasi (Grid Search & Class Weighting)")
    st.write(
        "Tuning hyperparameter Random Forest dilakukan dengan `GridSearchCV` 5-fold (18 kombinasi × 5 fold = 90 kali training), "
        "ditambah pembobotan kelas `class_weight='balanced'` dan `scale_pos_weight`."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline RF Multikelas (Sebelum GridSearch)", "69,15%")
    c2.metric("RF Multikelas (Sesudah GridSearch)", "69,46%", "+0,31 poin")
    c3.metric("Rasio Imbalance (Data Bersih Latih)", "0,596", "scale_pos_weight XGBoost")

    st.subheader("Ruang Pencarian Parameter & Hasil Terbaik")
    grid_df = pd.DataFrame([
        ("n_estimators", "[200, 300, 500]", "300"),
        ("max_depth", "[None, 30, 50]", "None"),
        ("min_samples_split", "[2, 3]", "2"),
        ("bootstrap", "[False]", "False"),
    ], columns=["Hyperparameter", "Kandidat Nilai", "Parameter Terbaik"])
    st.dataframe(grid_df, hide_index=True)

    st.markdown(
        """
        <div class="callout-box">
            <div class="callout-title">Hasil Optimasi</div>
            Pada target multikelas (skor 3-9), Grid Search hanya menaikkan akurasi sebesar 0,31 poin karena jumlah sampel pada skor 3 dan 9 sangat sedikit.
            Performa model baru membaik setelah target diubah menjadi klasifikasi biner, baris duplikat dihapus,
            dan ketimpangan kelas ditangani dengan <code>class_weight='balanced'</code> serta <code>scale_pos_weight=0.596</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 7: MODELLING & EVALUASI (PERBANDINGAN 2 ALGORITMA)
# ==============================================================================
def page_modelling():
    st.title("Modelling & Evaluasi (Perbandingan 2 Algoritma)")
    st.write(
        "Perbandingan Random Forest (Tree Ensemble) dan XGBoost (Gradient Boosting) "
        "menggunakan pipeline preprocessing dan data uji yang sama."
    )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        use_pca = st.toggle("Gunakan Reduksi Dimensi PCA (90%)", value=True)
    with col_opt2:
        drop_dup = st.toggle("Gunakan Data Bersih Tanpa Duplikat", value=True)
    with col_opt3:
        include_lr = st.checkbox("Sertakan Logistic Regression (Baseline)", value=False)

    res = latih_semua_model(use_pca=use_pca, drop_duplikat=drop_dup, include_lr=include_lr)
    df_eval = pd.DataFrame(res["eval"])
    df_metrics = df_eval[["Algoritma", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].set_index("Algoritma")

    st.subheader("Tabel Perbandingan Metrik Evaluasi")
    st.dataframe(df_metrics.style.format("{:.4f}").highlight_max(axis=0, color="#881337"))

    st.subheader("Grafik Perbandingan Skor Antar Algoritma")
    st.bar_chart(df_metrics)

    st.subheader("Confusion Matrix & Kurva ROC")
    y_test = res["y_test"]
    cm_cols = st.columns(len(df_eval))
    for idx, row in df_eval.iterrows():
        with cm_cols[idx]:
            st.write(f"**{row['Algoritma']}**")
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            cm = confusion_matrix(y_test, row["y_pred"])
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Kurang (<=5)", "Baik (>=6)"])
            disp.plot(cmap="RdPu", ax=ax, colorbar=False)
            ax.set_title(f"F1={row['F1-Score']:.3f} | Acc={row['Accuracy']:.3f}", fontsize=9)
            st.pyplot(fig)

    c_roc, c_fi = st.columns(2)
    with c_roc:
        st.write("**Kurva ROC Perbandingan Algoritma**")
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4))
        for nama, (fpr, tpr, auc_val) in res["roc"].items():
            ax_roc.plot(fpr, tpr, linewidth=2, label=f"{nama} (AUC={auc_val:.4f})")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8)
        ax_roc.grid(linestyle=":")
        st.pyplot(fig_roc)

    with c_fi:
        st.write("**Feature Importance Random Forest (Tanpa PCA)**")
        imp = pd.Series(res["rf_no_pca"].feature_importances_, index=FITUR_KIMIA).sort_values()
        fig_fi, ax_fi = plt.subplots(figsize=(5.5, 4))
        imp.plot.barh(color="#be185d", ax=ax_fi)
        ax_fi.set_xlabel("Importance")
        ax_fi.grid(axis="x", linestyle=":")
        st.pyplot(fig_fi)


# ==============================================================================
# HALAMAN 8: PREDIKSI SATU SAMPEL
# ==============================================================================
def page_prediksi_satu():
    st.title("Prediksi Satu Sampel Wine")
    st.write("Isi 11 parameter kimia wine untuk memprediksi kelas kualitasnya dengan Random Forest atau XGBoost.")

    res = latih_semua_model(use_pca=True, drop_duplikat=True, include_lr=False)
    nama_model_list = list(res["pipes"].keys())

    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        model_pilihan = st.selectbox("Pilih Algoritma Prediksi", nama_model_list)
    with col_p2:
        preset = st.selectbox("Isi Preset Contoh Sampel", ["Kustom / Default Median", "Contoh Wine Baik (Alkohol Tinggi)", "Contoh Wine Kurang Baik"])

    defaults = df_bersih[FITUR_KIMIA].median().to_dict()
    if preset == "Contoh Wine Baik (Alkohol Tinggi)":
        defaults.update({"alcohol": 13.6, "volatile acidity": 0.24, "density": 0.9905, "sulphates": 0.65})
    elif preset == "Contoh Wine Kurang Baik":
        defaults.update({"alcohol": 9.1, "volatile acidity": 0.68, "density": 0.9985, "residual sugar": 11.5})

    with st.form("form_prediksi_wine"):
        cols = st.columns(3)
        input_vals = {}
        for idx, fitur in enumerate(FITUR_KIMIA):
            min_v = float(df[fitur].min())
            max_v = float(df[fitur].max())
            step_v = 0.001 if fitur in ["chlorides", "density"] else 0.05
            with cols[idx % 3]:
                input_vals[fitur] = st.number_input(
                    fitur,
                    min_value=min_v,
                    max_value=max_v,
                    value=float(defaults[fitur]),
                    step=step_v,
                    format="%.4f" if fitur in ["chlorides", "density"] else "%.2f",
                )
        submitted = st.form_submit_button("Prediksi Kualitas Wine", type="primary")

    if submitted:
        df_input = pd.DataFrame([input_vals])[FITUR_KIMIA]
        pipe = res["pipes"][model_pilihan]
        pred_cls = int(pipe.predict(df_input)[0])
        prob_baik = float(pipe.predict_proba(df_input)[0, 1])

        r1, r2 = st.columns(2)
        if pred_cls == 1:
            r1.success("### Hasil Prediksi: **Wine Baik (Quality >= 6)**")
        else:
            r1.error("### Hasil Prediksi: **Wine Kurang Baik (Quality <= 5)**")
        r2.metric("Probabilitas Kelas Baik (>=6)", f"{prob_baik*100:.2f}%")


# ==============================================================================
# HALAMAN 9: PREDIKSI MASSAL (CSV)
# ==============================================================================
def page_prediksi_massal():
    st.title("Prediksi Massal (Upload CSV)")
    st.write("Unggah file CSV berisi 11 kolom fitur kimia wine untuk memprediksi banyak sampel sekaligus.")

    res = latih_semua_model(use_pca=True, drop_duplikat=True, include_lr=False)
    model_pilihan = st.selectbox("Pilih Algoritma untuk Prediksi Massal", list(res["pipes"].keys()))

    contoh_csv = df_bersih[FITUR_KIMIA].head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh Contoh Template CSV (10 Baris)",
        data=contoh_csv,
        file_name="template_wine_quality.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload file CSV Wine Quality", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        kolom_kurang = [k for k in FITUR_KIMIA if k not in df_up.columns]
        if kolom_kurang:
            st.error(f"Kolom berikut tidak ditemukan di CSV Anda: {', '.join(kolom_kurang)}")
            st.stop()

        pipe = res["pipes"][model_pilihan]
        X_up = df_up[FITUR_KIMIA]
        preds = pipe.predict(X_up)
        probs = pipe.predict_proba(X_up)[:, 1]

        df_hasil = df_up.copy()
        df_hasil["Prediksi_Target"] = preds
        df_hasil["Status_Prediksi"] = pd.Series(preds).map({0: "Kurang Baik (<=5)", 1: "Baik (>=6)"})
        df_hasil["Probabilitas_Baik"] = np.round(probs, 4)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Data Diunggah", f"{len(df_hasil):,}")
        m2.metric("Prediksi Baik (>=6)", f"{int((preds == 1).sum()):,}")
        m3.metric("Prediksi Kurang Baik (<=5)", f"{int((preds == 0).sum()):,}")

        st.dataframe(df_hasil)
        csv_out = df_hasil.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Hasil Prediksi (CSV)",
            data=csv_out,
            file_name="hasil_prediksi_wine.csv",
            mime="text/csv",
        )


# ==============================================================================
# HALAMAN 10: KESIMPULAN & SARAN
# ==============================================================================
def page_kesimpulan():
    st.title("Kesimpulan & Saran")
    st.markdown(
        """
        ### Kesimpulan
        1. Dataset Wine Quality berisi 6.497 sampel mentah dengan 11 fitur kimia dan 0 missing values. Setelah 1.177 baris duplikat dihapus, tersisa 5.320 data bersih.
        2. Pada target multikelas (skor 3-9), Random Forest hanya mencapai akurasi 69,15% dan naik tipis menjadi 69,46% (+0,31 poin) setelah Grid Search karena kelas minoritas pada skor 3 dan 9 sangat sedikit.
        3. Pada tahap EDA, `residual sugar` memiliki skewness 1,435 yang tidak berubah setelah `StandardScaler`, tetapi turun menjadi 0,415 dengan transformasi `np.log1p`. Sementara itu, sampel dengan kadar `alcohol` di atas 14,0% vol memiliki proporsi kelas Baik 66,7% (lebih tinggi dari populasi 63,3%), sehingga outlier ini tetap dipertahankan.
        4. Menghapus 1.177 duplikat mencegah kebocoran data uji sebesar 27,1% dan membuat evaluasi lebih realistis (Accuracy RF + PCA turun dari 81,69% ke 73,87%).
        5. Reduksi dimensi dengan PCA merangkum 11 fitur kimia menjadi 8 komponen utama dengan mempertahankan 94,46% varians.
        6. Pada data bersih dengan PCA, Random Forest (F1 = 0,8000, ROC-AUC = 0,7998) dan XGBoost (Accuracy = 0,7500, F1 = 0,7982, ROC-AUC = 0,7988) sama-sama mengungguli Logistic Regression baseline (Accuracy = 0,7030).

        ### Batasan & Saran Lanjutan
        - Evaluasi masih memakai satu kali stratified split (80/20); eksperimen berikutnya bisa menggunakan k-fold cross-validation agar hasil lebih stabil.
        - Kolom `type` (red/white) belum dipakai sebagai fitur latih; menambahkan one-hot encoding untuk `type` serta tuning hyperparameter pada XGBoost layak dicoba.
        """
    )


# ==============================================================================
# NAVIGASI SIDEBAR TERSTRUKTUR (MENGIKUTI REFERENSI 2)
# ==============================================================================
pg = st.navigation(
    {
        "Pengantar": [
            st.Page(page_beranda, title="Beranda", icon=":material/home:"),
            st.Page(page_tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
            st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
        ],
        "Pengolahan & Model": [
            st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:"),
            st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/hub:"),
            st.Page(page_optimasi, title="Teknik Optimasi (Grid Search)", icon=":material/auto_fix_high:"),
            st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
        ],
        "Penerapan": [
            st.Page(page_prediksi_satu, title="Prediksi Satu Sampel", icon=":material/science:"),
            st.Page(page_prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
            st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:"),
        ],
    }
)

with st.sidebar:
    st.divider()
    st.caption(
        "Tugas Machine Learning\n\n"
        "Klasifikasi Kualitas Wine - Dataset Wine Quality\n\n"
        "**Disusun oleh:**\n\n"
        "Kelompok 5 (05TPLP015)\n\n"
        "Muhamad Alfikri Ardhana (255211400611)\n\n"
        "Universitas Pamulang"
    )

pg.run()