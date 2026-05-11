import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(input_path, output_path):

    # Load dataset
    df = pd.read_csv(input_path)

    # Copy dataset
    df_pre = df.copy()

    # Convert TotalCharges ke numerik
    df_pre['TotalCharges'] = pd.to_numeric(
        df_pre['TotalCharges'],
        errors='coerce'
    )

    # Handle missing values
    df_pre = df_pre.dropna()

    # Hapus duplikasi
    df_pre = df_pre.drop_duplicates()

    # Drop kolom tidak relevan
    df_pre = df_pre.drop(columns=['customerID'])

    # Encoding target
    df_pre['Churn'] = df_pre['Churn'].map({
        'Yes': 1,
        'No': 0
    })

    # Ambil kolom kategorikal
    categorical_cols = df_pre.select_dtypes(
        include=['object']
    ).columns.tolist()

    # One-hot encoding
    df_pre = pd.get_dummies(
        df_pre,
        columns=categorical_cols,
        drop_first=True
    )

    # Pisahkan fitur dan target
    X = df_pre.drop('Churn', axis=1)
    y = df_pre['Churn']

    # Ambil kolom numerik
    numerical_cols = X.select_dtypes(
        include=['int64', 'float64']
    ).columns.tolist()

    # Scaling
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(
        X[numerical_cols]
    )

    # Gabungkan kembali
    final_df = pd.concat([X, y], axis=1)

    # Simpan hasil preprocessing
    final_df.to_csv(output_path, index=False)

    print(f"Preprocessing selesai. File disimpan di: {output_path}")


if __name__ == "__main__":

    import kagglehub
    import os

    path = kagglehub.dataset_download(
        "blastchar/telco-customer-churn"
    )

    input_file = os.path.join(
        path,
        "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    preprocess_data(
        input_path=input_file,
        output_path="preprocessing/telco_preprocessing.csv"
    )