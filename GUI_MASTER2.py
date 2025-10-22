import warnings
warnings.filterwarnings('ignore')

from subprocess import call
import tkinter as tk
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageTk
from tkinter import ttk
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from mlxtend.plotting import plot_confusion_matrix
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from joblib import dump
import xgboost as xgb
try:
    from ydata_profiling import ProfileReport
    _has_ydata_profiling = True
except Exception:
    ProfileReport = None  # type: ignore
    _has_ydata_profiling = False
from sklearn.model_selection import StratifiedKFold, cross_val_score


# Khởi tạo cửa sổ như ban đầu (không khung cuộn)
root = tk.Tk()
root.title("Hệ thống phát hiện béo phì bằng ML")

w, h = root.winfo_screenwidth(), root.winfo_screenheight()
root.geometry("%dx%d+0+0" % (w, h))

# Đặt màu nền cửa sổ
root.configure(bg='#f0f0f0')

lbl = tk.Label(root, text="Phát hiện bệnh béo phì", font=("Times New Roman", 20, 'bold'),
               background="white", borderwidth=5, relief='solid', fg="red", width=50)
lbl.place(x=250, y=20)

# Chiến lược cross validation
def cross_validate_model(model, X, y, cv_splits=5):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"Độ chính xác cross-validation {model.__class__.__name__}: {scores}")
    print(f"Trung bình chính xác {model.__class__.__name__}: {scores.mean():.4f}")
    return scores

# Hàm huấn luyện mô hình SVM
def Model_Training_SVM():
    df = pd.read_csv('Obesity-raw-dataset.csv')
    if _has_ydata_profiling:
        profile = ProfileReport(df, title="Báo cáo béo phì", explorative=True)
        profile.to_file("diabetes_report.html")
    else:
        print("ydata_profiling is not installed; skipping profile report.")

    # Mã hóa các thuộc tính phân loại
    label_encoders = {}
    categorical_features = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'MTRANS', 'CAEC', 'SCC', 'CALC']
    for column in categorical_features:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

    # Mã hóa biến mục tiêu
    le_target = LabelEncoder()
    df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])

    feature_names = df.drop('NObeyesdad', axis=1).columns

    # Tách thuộc tính và nhãn
    X = df.drop('NObeyesdad', axis=1).values
    y = df['NObeyesdad'].values

    # Chuẩn hóa dữ liệu số
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    svm_model = SVC(kernel='linear')
    cross_validate_model(svm_model, X, y)

    # Chia dữ liệu train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Khởi tạo bộ phân loại SVC
    model = SVC(kernel='linear')
    model.fit(X_train, y_train)

    # 2. Lấy các hệ số (coefficients)
    importances = model.coef_[0]

# 3. Chuyển đổi thành phần trăm để có báo cáo như của bạn
# Lấy giá trị tuyệt đối vì độ lớn mới quan trọng, không phải dấu
    abs_importances = np.abs(importances)
    percentage_importances = 100 * (abs_importances / abs_importances.sum())

# 4. Tạo DataFrame để xem kết quả
    feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance (%)': percentage_importances
})

# Sắp xếp để xem các đặc trưng quan trọng nhất
    feature_importance_df = feature_importance_df.sort_values(by='Importance (%)', ascending=False)

    print(feature_importance_df)
    # Dự đoán
    y_pred = model.predict(X_test)

    # Đánh giá mô hình
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác kiểm tra: {accuracy * 100:.2f}%")
    class_names = [str(cls) for cls in le_target.classes_]

    # Báo cáo phân loại
    report = classification_report(y_test, y_pred, target_names=class_names)
    print("\nBáo cáo phân loại:")
    print(report)

    # Ma trận nhầm lẫn
    cm = confusion_matrix(y_test, y_pred)
    print("\nMa trận nhầm lẫn:")
    print(cm)

    # Vẽ ma trận nhầm lẫn
    fig, ax = plot_confusion_matrix(conf_mat=cm, figsize=(6, 6), cmap=plt.cm.Greens)
    plt.xlabel('Dự đoán', fontsize=18)
    plt.ylabel('Thực tế', fontsize=18)
    plt.title('Ma trận nhầm lẫn - SVM', fontsize=18)
    plt.savefig("svm_CM.png")
    plt.show()

    # Hiển thị độ chính xác và lưu mô hình
    label4 = tk.Label(root, text=f"{report}\nĐộ chính xác: {accuracy * 100:.2f}%\nMô hình đã lưu: svm_obesity_model.joblib",
                      bg='#abebc6', fg='black', font=("Tempus Sans ITC", 14), borderwidth=2, relief='solid')
    label4.place(x=350, y=200)

    dump(model, "svm_obesity_model.joblib")
    print("Đã lưu mô hình: svm_obesity_model.joblib")

    dump(scaler, "scaler.joblib")
    print("Đã lưu bộ chuẩn hóa scaler")

    dump(label_encoders, "label_encoders.joblib")
    print("Đã lưu bộ mã hóa nahnx label_encoders")

    dump(le_target, "le_target.joblib")
    print("Đã lưu bộ mã hóa nhãn le_target")

    ##### Cập nhật hình nền với ma trận nhầm lẫn
    cm_image = Image.open('svm_CM.png')
    cm_image = cm_image.resize((320, 320), Image.Resampling.LANCZOS)
    cm_photo = ImageTk.PhotoImage(cm_image)

    root.cm_image = cm_photo  # Lưu tham chiếu để tránh bị xóa bộ nhớ

    cm_label = tk.Label(root, image=cm_photo, borderwidth=3, relief='solid')
    cm_label.place(x=800, y=200)


# Hàm huấn luyện mô hình XGBoost
def Model_Training_XG():
    df = pd.read_csv('Obesity-raw-dataset.csv')

    # Mã hóa các thuộc tính phân loại
    label_encoders = {}
    categorical_features = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'MTRANS', 'CAEC', 'SCC', 'CALC']
    for column in categorical_features:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

    # Mã hóa biến mục tiêu
    le_target = LabelEncoder()
    df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])

    # Tách thuộc tính và nhãn
    X = df.drop('NObeyesdad', axis=1).values
    y = df['NObeyesdad'].values

    # Chuẩn hóa dữ liệu số
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    xgb_model = xgb.XGBClassifier(eval_metric='mlogloss', random_state=42)
    cross_validate_model(xgb_model, X, y)

    # Chia dữ liệu train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Khởi tạo bộ phân loại XGBoost
    model = xgb.XGBClassifier()
    model.fit(X_train, y_train)

    # Dự đoán
    y_pred = model.predict(X_test)

    # Đánh giá mô hình
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác kiểm tra: {accuracy * 100:.2f}%")
    class_names = [str(cls) for cls in le_target.classes_]

    # Báo cáo phân loại
    report = classification_report(y_test, y_pred, target_names=class_names)
    print("\nBáo cáo phân loại:")
    print(report)

    # Ma trận nhầm lẫn
    cm = confusion_matrix(y_test, y_pred)
    print("\nMa trận nhầm lẫn:")
    print(cm)

    # Vẽ ma trận nhầm lẫn
    fig, ax = plot_confusion_matrix(conf_mat=cm, figsize=(6, 6), cmap=plt.cm.Blues)
    plt.xlabel('Dự đoán', fontsize=18)
    plt.ylabel('Thực tế', fontsize=18)
    plt.title('Ma trận nhầm lẫn - XGBoost', fontsize=18)
    plt.savefig("xgboost_CM.png")
    plt.show()

    # Hiển thị độ chính xác và lưu mô hình
    label4 = tk.Label(root, text=f"{report}\nĐộ chính xác: {accuracy * 100:.2f}%\nMô hình đã lưu: xgboost_obesity_model.joblib",
                      bg='#abebc6', fg='black', font=("Tempus Sans ITC", 14), borderwidth=2, relief='solid')
    label4.place(x=350, y=200)

    dump(model, "xgboost_obesity_model.joblib")
    print("Đã lưu mô hình: xgboost_obesity_model.joblib")

    dump(scaler, "scaler.joblib")
    print("Đã lưu bộ chuẩn hóa scaler")

    dump(label_encoders, "label_encoders.joblib")
    print("Đã lưu bộ mã hóa nahnx label_encoders")

    dump(le_target, "le_target.joblib")
    print("Đã lưu bộ mã hóa nhãn le_target")

    ##### Cập nhật hình nền với ma trận nhầm lẫn
    cm_image = Image.open('xgboost_CM.png')
    cm_image = cm_image.resize((320, 320), Image.Resampling.LANCZOS)
    cm_photo = ImageTk.PhotoImage(cm_image)

    root.cm_image = cm_photo

    cm_label = tk.Label(root, image=cm_photo, borderwidth=3, relief='solid')
    cm_label.place(x=800, y=200)


# Hàm huấn luyện mô hình RandomForest
def Model_Training_RF():
    df = pd.read_csv('Obesity-raw-dataset.csv')

    # Mã hóa các thuộc tính phân loại
    label_encoders = {}
    categorical_features = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'MTRANS', 'CAEC', 'SCC', 'CALC']
    for column in categorical_features:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

    # Mã hóa biến mục tiêu
    le_target = LabelEncoder()
    df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])

    # Tách thuộc tính và nhãn
    X = df.drop('NObeyesdad', axis=1).values
    y = df['NObeyesdad'].values

    # Chuẩn hóa dữ liệu số
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    cross_validate_model(rf_model, X, y)

    # Chia dữ liệu train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Khởi tạo bộ phân loại RandomForest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Dự đoán
    y_pred = model.predict(X_test)

    # Đánh giá mô hình
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác kiểm tra: {accuracy * 100:.2f}%")
    class_names = [str(cls) for cls in le_target.classes_]

    # Báo cáo phân loại
    report = classification_report(y_test, y_pred, target_names=class_names)
    print("\nBáo cáo phân loại:")
    print(report)

    # Ma trận nhầm lẫn
    cm = confusion_matrix(y_test, y_pred)
    print("\nMa trận nhầm lẫn:")
    print(cm)

    # Vẽ ma trận nhầm lẫn
    fig, ax = plot_confusion_matrix(conf_mat=cm, figsize=(6, 6), cmap=plt.cm.Oranges)
    plt.xlabel('Dự đoán', fontsize=18)
    plt.ylabel('Thực tế', fontsize=18)
    plt.title('Ma trận nhầm lẫn - RandomForest', fontsize=18)
    plt.savefig("rf_CM.png")
    plt.show()

    # Hiển thị độ chính xác và lưu mô hình
    label4 = tk.Label(root, text=f"{report}\nĐộ chính xác: {accuracy * 100:.2f}%\nMô hình đã lưu: rf_obesity_model.joblib",
                      bg='#abebc6', fg='black', font=("Tempus Sans ITC", 14), borderwidth=2, relief='solid')
    label4.place(x=350, y=200)

    dump(model, "rf_obesity_model.joblib")
    print("Đã lưu mô hình: rf_obesity_model.joblib")

    dump(scaler, "scaler.joblib")
    print("Đã lưu bộ chuẩn hóa scaler")

    dump(label_encoders, "label_encoders.joblib")
    print("Đã lưu bộ mã hóa nahnx label_encoders")

    dump(le_target, "le_target.joblib")
    print("Đã lưu bộ mã hóa nhãn le_target")

    ##### Cập nhật hình nền với ma trận nhầm lẫn
    cm_image = Image.open('rf_CM.png')
    cm_image = cm_image.resize((320, 320), Image.Resampling.LANCZOS)
    cm_photo = ImageTk.PhotoImage(cm_image)

    root.cm_image = cm_photo

    cm_label = tk.Label(root, image=cm_photo, borderwidth=3, relief='solid')
    cm_label.place(x=800, y=200)


# Nút bấm
button3 = tk.Button(root, font=('times', 18, 'bold'), bg="#6495ED", fg="white",
                    text="Huấn luyện SVM", command=Model_Training_SVM, width=20, height=1)
button3.place(x=20, y=150)

button3 = tk.Button(root, foreground="white", background="#6495ED", font=("times", 18, "bold"),
                    text="Huấn luyện XG-Boost", command=Model_Training_XG, width=20, height=1)
button3.place(x=20, y=220)

button3 = tk.Button(root, foreground="white", background="#6495ED", font=("times", 18, "bold"),
                    text="Huấn luyện RF", command=Model_Training_RF, width=20, height=1)
button3.place(x=20, y=290)


# Gọi file test
def call_file():
    from subprocess import call
    call(["python", "testing.py"])

# Mở cửa sổ test
def call_file():
    root.destroy()
    try:
        from subprocess import call
        call(["python", "testing.py"])
    except Exception as e:
        print(f"Lỗi: {str(e)}")

# Nút Test Obesity
button4 = tk.Button(root, foreground="white", background="green", font=("times", 18, "bold"),
                    text="Kiểm tra Béo phì", command=call_file, width=20, height=1)
button4.place(x=20, y=460)

exit1 = tk.Button(root, text="Thoát", command=root.destroy, width=20, height=1, font=('times', 18, 'bold'),
                  bg="red", fg="white")
exit1.place(x=20, y=530)

root.mainloop()
