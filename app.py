import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Pastikan nama file Excel sesuai dengan yang diletakkan di folder proyek
EXCEL_PATH = os.path.join(os.path.dirname(__file__), "Pipeline_10_WeakLearners_AdaBoost_Final_v2.xlsx")

DAFTAR_PAKAR = [
    ("H1", "gender", "==", 0, "Gender == Female (0)"),
    ("H2", "tenure", "<", 0.4, "Tenure (Norm) < 0.4"),
    ("H3", "InternetService", "==", 2, "Internet == Fiber optic (2)"),
    ("H4", "Contract", "==", 0, "Contract == Month-to-month (0)"),
    ("H5", "PaymentMethod", "==", 0, "Payment == Electronic check (0)"),
    ("H6", "MonthlyCharges", ">", 0.5, "MonthlyCharges (Norm) > 0.5"),
    ("H7", "TotalCharges", "<", 0.3, "TotalCharges (Norm) < 0.3"),
    ("H8", "SeniorCitizen", "==", 1, "SeniorCitizen == Ya (1)"),
    ("H9", "OnlineSecurity", "==", 0, "OnlineSecurity == No (0)"),
    ("H10", "MultipleLines", "==", 1, "MultipleLines == Yes (1)"),
]

PEMBAGIAN_FOLD = [
    ([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3]),
    ([0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15], [4, 5, 6, 7]),
    ([0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15], [8, 9, 10, 11]),
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 13, 14, 15]),
]


def cek_kondisi(nilai, operator, batas):
    if operator == "==":
        return nilai == batas
    elif operator == "<":
        return nilai < batas
    elif operator == ">":
        return nilai > batas
    return False


def latih_model_adaboost():
    df_mentah = pd.read_excel(EXCEL_PATH, sheet_name="1_Data_Mentah")

    # 1. Data Cleaning
    df_clean = df_mentah.copy()
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").fillna(0.0)
    df_clean["tenure"] = pd.to_numeric(df_clean["tenure"], errors="coerce").fillna(0.0)
    df_clean["MonthlyCharges"] = pd.to_numeric(df_clean["MonthlyCharges"], errors="coerce").fillna(0.0)
    df_clean["SeniorCitizen"] = pd.to_numeric(df_clean["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    # 2. Label Encoding
    df_enc = df_clean.copy()
    df_enc["gender"] = df_clean["gender"].replace({"Male": 1, "Female": 0}).astype(int)
    df_enc["InternetService"] = df_clean["InternetService"].replace({"No": 0, "DSL": 1, "Fiber optic": 2}).astype(int)
    df_enc["Contract"] = df_clean["Contract"].replace({"Month-to-month": 0, "One year": 1, "Two year": 2}).astype(int)
    df_enc["PaymentMethod"] = df_clean["PaymentMethod"].replace({
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3
    }).astype(int)
    df_enc["OnlineSecurity"] = df_clean["OnlineSecurity"].replace({"Yes": 1, "No": 0, "No internet service": 0}).astype(int)
    df_enc["MultipleLines"] = df_clean["MultipleLines"].replace({"Yes": 1, "No": 0, "No phone service": 0}).astype(int)
    df_enc["Churn"] = df_clean["Churn"].replace({"Yes": 1, "No": -1}).astype(int)

    # 3. Normalisasi Min-Max
    df_norm = df_enc.copy()
    batas_minmax = {}
    for kolom in ["tenure", "MonthlyCharges", "TotalCharges"]:
        v_min = float(df_enc[kolom].min())
        v_max = float(df_enc[kolom].max())
        batas_minmax[kolom] = (v_min, v_max)
        df_norm[kolom] = (df_enc[kolom] - v_min) / (v_max - v_min)

    # 4. Training 4-Fold Cross-Validation
    semua_alpha = []
    rekap_cv = []

    for nomor_fold in range(4):
        baris_latih, baris_uji = PEMBAGIAN_FOLD[nomor_fold]
        data_latih = df_norm.iloc[baris_latih]
        data_uji = df_norm.iloc[baris_uji]

        bobot = [1 / 12] * 12
        alpha_fold = []

        for aturan in DAFTAR_PAKAR:
            _, kolom_fitur, operator, batas, _ = aturan
            tebakan_pakar = [1 if cek_kondisi(val, operator, batas) else -1 for val in data_latih[kolom_fitur]]

            jawaban_asli = list(data_latih["Churn"])
            total_error = sum(bobot[i] for i in range(len(jawaban_asli)) if tebakan_pakar[i] != jawaban_asli[i])

            if total_error == 0:
                alpha = 2.5
            elif total_error >= 1:
                alpha = -2.5
            else:
                alpha = float(0.5 * np.log((1 - total_error) / total_error))

            bobot_baru = [
                bobot[i] * np.exp(-alpha * jawaban_asli[i] * tebakan_pakar[i])
                for i in range(len(jawaban_asli))
            ]
            total_bobot_baru = sum(bobot_baru)
            bobot = [b / total_bobot_baru for b in bobot_baru]
            alpha_fold.append(alpha)

        semua_alpha.append(alpha_fold)

        jawaban_uji_asli = list(data_uji["Churn"])
        jumlah_benar = 0
        for baris in range(len(data_uji)):
            skor_voting = 0.0
            for p in range(len(DAFTAR_PAKAR)):
                _, kolom_fitur, operator, batas, _ = DAFTAR_PAKAR[p]
                nilai = data_uji[kolom_fitur].iloc[baris]
                tebakan = 1 if cek_kondisi(nilai, operator, batas) else -1
                skor_voting += tebakan * alpha_fold[p]

            prediksi_akhir = 1 if skor_voting > 0 else -1
            if prediksi_akhir == jawaban_uji_asli[baris]:
                jumlah_benar += 1

        rekap_cv.append({
            "Tahap": f"Fold {nomor_fold + 1}",
            "Sampel": 4,
            "Benar": jumlah_benar,
            "Salah": 4 - jumlah_benar,
            "Akurasi": round((jumlah_benar / 4) * 100, 2)
        })

    avg_alpha = [float(sum(semua_alpha[f][p] for f in range(4)) / 4) for p in range(10)]

    # 5. Evaluasi Holdout (Baris indeks 16-19)
    data_holdout = df_norm.iloc[16:20]
    jawaban_holdout_asli = list(data_holdout["Churn"])
    holdout_benar = 0
    for baris in range(len(data_holdout)):
        skor_voting = 0.0
        for p in range(len(DAFTAR_PAKAR)):
            _, kolom_fitur, operator, batas, _ = DAFTAR_PAKAR[p]
            nilai = data_holdout[kolom_fitur].iloc[baris]
            tebakan = 1 if cek_kondisi(nilai, operator, batas) else -1
            skor_voting += tebakan * avg_alpha[p]
        prediksi_akhir = 1 if skor_voting > 0 else -1
        if prediksi_akhir == jawaban_holdout_asli[baris]:
            holdout_benar += 1

    total_benar_cv = sum(item["Benar"] for item in rekap_cv)
    rekap_cv.append({
        "Tahap": "Rata-Rata CV",
        "Sampel": 16,
        "Benar": total_benar_cv,
        "Salah": 16 - total_benar_cv,
        "Akurasi": round((total_benar_cv / 16) * 100, 2)
    })
    rekap_cv.append({
        "Tahap": "Holdout Akhir",
        "Sampel": 4,
        "Benar": holdout_benar,
        "Salah": 4 - holdout_benar,
        "Akurasi": round((holdout_benar / 4) * 100, 2)
    })

    tabel_alpha = []
    for p in range(10):
        tabel_alpha.append({
            "pakar": DAFTAR_PAKAR[p][0],
            "fitur": DAFTAR_PAKAR[p][1],
            "aturan": DAFTAR_PAKAR[p][4],
            "fold_1": round(semua_alpha[0][p], 4),
            "fold_2": round(semua_alpha[1][p], 4),
            "fold_3": round(semua_alpha[2][p], 4),
            "fold_4": round(semua_alpha[3][p], 4),
            "avg_alpha": round(avg_alpha[p], 4)
        })

    return {
        "batas_minmax": batas_minmax,
        "avg_alpha": avg_alpha,
        "tabel_alpha": tabel_alpha,
        "tabel_evaluasi": rekap_cv,
        "dataset_preview": df_mentah.to_dict(orient="records")
    }


# Latih model saat server dinyalakan
MODEL_STATE = latih_model_adaboost()


@app.route("/", methods=["GET", "POST"])
def index():
    hasil_prediksi = None
    form_values = {
        "cust_id": "CUST-101",
        "gender": 0,
        "tenure": 12.0,
        "internet": 2,
        "contract": 0,
        "payment": 0,
        "monthly": 75.5,
        "total": 906.0,
        "senior": 0,
        "security": 0,
        "multiple": 1,
    }

    if request.method == "POST":
        form_values = {
            "cust_id": request.form.get("cust_id", "CUST-101").strip() or "CUST-101",
            "gender": int(request.form.get("gender", 0)),
            "tenure": float(request.form.get("tenure", 0)),
            "internet": int(request.form.get("internet", 0)),
            "contract": int(request.form.get("contract", 0)),
            "payment": int(request.form.get("payment", 0)),
            "monthly": float(request.form.get("monthly", 0)),
            "total": float(request.form.get("total", 0)),
            "senior": int(request.form.get("senior", 0)),
            "security": int(request.form.get("security", 0)),
            "multiple": int(request.form.get("multiple", 0)),
        }

        batas_mm = MODEL_STATE["batas_minmax"]
        avg_alpha = MODEL_STATE["avg_alpha"]

        tenure_norm = (form_values["tenure"] - batas_mm["tenure"][0]) / (batas_mm["tenure"][1] - batas_mm["tenure"][0])
        monthly_norm = (form_values["monthly"] - batas_mm["MonthlyCharges"][0]) / (batas_mm["MonthlyCharges"][1] - batas_mm["MonthlyCharges"][0])
        total_norm = (form_values["total"] - batas_mm["TotalCharges"][0]) / (batas_mm["TotalCharges"][1] - batas_mm["TotalCharges"][0])

        data_user = {
            "gender": form_values["gender"],
            "tenure": tenure_norm,
            "InternetService": form_values["internet"],
            "Contract": form_values["contract"],
            "PaymentMethod": form_values["payment"],
            "MonthlyCharges": monthly_norm,
            "TotalCharges": total_norm,
            "SeniorCitizen": form_values["senior"],
            "OnlineSecurity": form_values["security"],
            "MultipleLines": form_values["multiple"],
        }

        detail_vote = []
        skor_total_user = 0.0

        for p in range(len(DAFTAR_PAKAR)):
            nama_pakar, kolom_fitur, operator, batas, deskripsi = DAFTAR_PAKAR[p]
            nilai = data_user[kolom_fitur]
            cocok = cek_kondisi(nilai, operator, batas)
            tebakan = 1 if cocok else -1
            skor_pakar = tebakan * avg_alpha[p]
            skor_total_user += skor_pakar

            detail_vote.append({
                "pakar": f"{nama_pakar} ({kolom_fitur})",
                "aturan": deskripsi,
                "nilai_input": round(nilai, 4) if isinstance(nilai, float) else nilai,
                "tebakan": "+1 (Churn)" if tebakan == 1 else "-1 (Stay)",
                "skor": round(skor_pakar, 4)
            })

        is_churn = skor_total_user > 0
        hasil_prediksi = {
            "cust_id": form_values["cust_id"],
            "skor_total": round(skor_total_user, 4),
            "kode": 1 if is_churn else -1,
            "status": "YES (CHURN)" if is_churn else "NO (TIDAK CHURN)",
            "is_churn": is_churn,
            "detail_vote": detail_vote,
            "labels": [d["pakar"] for d in detail_vote],
            "scores": [d["skor"] for d in detail_vote]
        }

    return render_template(
        "index.html",
        tabel_alpha=MODEL_STATE["tabel_alpha"],
        tabel_evaluasi=MODEL_STATE["tabel_evaluasi"],
        batas_minmax=MODEL_STATE["batas_minmax"],
        dataset_preview=MODEL_STATE["dataset_preview"],
        form_values=form_values,
        hasil_prediksi=hasil_prediksi
    )


if __name__ == "__main__":
    app.run(debug=True)