import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ==========================
# KONFIGURASI FILE
# ==========================

DATA_PATH = "hasil_segmentasi_pelanggan.csv"
MODEL_PATH = "kmeans_model.pkl"
SCALER_PATH = "scaler.pkl"

# ==========================
# LOAD DATA DAN MODEL
# ==========================

df = pd.read_csv(DATA_PATH)

kmeans = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ==========================
# KONFIGURASI HALAMAN
# ==========================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

st.title("Customer Segmentation Dashboard")

st.write(
    "Dashboard ini digunakan untuk menampilkan hasil segmentasi pelanggan "
    "dan melakukan prediksi cluster untuk customer baru."
)

# ==========================
# DESKRIPSI CLUSTER
# ==========================

cluster_desc = {
    0: "Pelanggan Hemat",
    1: "Pelanggan Aktif",
    2: "Pelanggan Premium",
    3: "Pendapatan Tinggi - Belanja Rendah",
    4: "Pelanggan Stabil"
}

# ==========================
# INPUT CUSTOMER BARU
# ==========================

st.subheader("Input Customer Baru")

with st.form("form_customer_baru"):
    gender_input = st.text_input(
        "Gender",
        placeholder="Contoh: Male atau Female"
    )

    age_input = st.text_input(
        "Age",
        placeholder="Contoh: 25"
    )

    income_input = st.text_input(
        "Annual Income (k$)",
        placeholder="Contoh: 50"
    )

    spending_input = st.text_input(
        "Spending Score (1-100)",
        placeholder="Contoh: 75"
    )

    submit = st.form_submit_button("Prediksi Cluster")

if submit:
    try:
        gender = gender_input.strip().title()
        age = int(age_input.strip())
        income = int(income_input.strip())
        spending = int(spending_input.strip())

        if gender not in ["Male", "Female"]:
            st.error("Gender harus diisi Male atau Female.")

        elif age < 18 or age > 100:
            st.error("Age harus berada pada rentang 18 sampai 100.")

        elif income < 0:
            st.error("Annual Income tidak boleh negatif.")

        elif spending < 1 or spending > 100:
            st.error("Spending Score harus berada pada rentang 1 sampai 100.")

        else:
            new_customer_id = int(df["CustomerID"].max()) + 1

            new_customer = pd.DataFrame({
                "CustomerID": [new_customer_id],
                "Gender": [gender],
                "Age": [age],
                "Annual Income (k$)": [income],
                "Spending Score (1-100)": [spending]
            })

            fitur_customer_baru = new_customer[
                [
                    "Age",
                    "Annual Income (k$)",
                    "Spending Score (1-100)"
                ]
            ]

            fitur_scaled = scaler.transform(fitur_customer_baru)

            cluster = int(kmeans.predict(fitur_scaled)[0])

            new_customer["Cluster"] = cluster

            df = pd.concat([df, new_customer], ignore_index=True)

            df.to_csv(DATA_PATH, index=False)

            st.success("Customer baru berhasil ditambahkan ke dataset.")

            st.subheader("Hasil Prediksi Customer Baru")

            st.dataframe(
                new_customer[
                    [
                        "CustomerID",
                        "Gender",
                        "Age",
                        "Annual Income (k$)",
                        "Spending Score (1-100)",
                        "Cluster"
                    ]
                ],
                use_container_width=True
            )

            st.info(
                f"CustomerID {new_customer_id} masuk ke Cluster {cluster} "
                f"({cluster_desc.get(cluster, 'Cluster Pelanggan')})."
            )

    except ValueError:
        st.error(
            "Age, Annual Income, dan Spending Score harus diisi dengan angka."
        )

st.divider()

# ==========================
# RINGKASAN DATASET
# ==========================

st.subheader("Ringkasan Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Customer", len(df))

with col2:
    st.metric("Jumlah Cluster", df["Cluster"].nunique())

with col3:
    st.metric("Customer ID Terakhir", int(df["CustomerID"].max()))

# ==========================
# DATASET CUSTOMER
# ==========================

st.subheader("Dataset Customer")

st.dataframe(
    df[
        [
            "CustomerID",
            "Gender",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Cluster"
        ]
    ],
    use_container_width=True
)

# ==========================
# INTERPRETASI CLUSTER
# ==========================

st.subheader("Interpretasi Cluster")

interpretasi_cluster = pd.DataFrame({
    "Cluster": list(cluster_desc.keys()),
    "Nama Segmentasi": list(cluster_desc.values())
})

st.dataframe(interpretasi_cluster, use_container_width=True)

# ==========================
# JUMLAH CUSTOMER PER CLUSTER
# ==========================

st.subheader("Jumlah Customer per Cluster")

cluster_count = df["Cluster"].value_counts().sort_index()

fig, ax = plt.subplots()

ax.bar(
    cluster_count.index,
    cluster_count.values
)

ax.set_xlabel("Cluster")
ax.set_ylabel("Jumlah Customer")
ax.set_title("Jumlah Customer pada Setiap Cluster")

st.pyplot(fig)

# ==========================
# VISUALISASI HASIL CLUSTERING
# ==========================

st.subheader("Visualisasi Hasil Clustering")

fig, ax = plt.subplots()

scatter = ax.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"]
)

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("Customer Segmentation Berdasarkan Income dan Spending Score")

st.pyplot(fig)

# ==========================
# KARAKTERISTIK SETIAP CLUSTER
# ==========================

st.subheader("Karakteristik Setiap Cluster")

cluster_summary = df.groupby("Cluster")[
    [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
].mean()

st.dataframe(cluster_summary, use_container_width=True)

