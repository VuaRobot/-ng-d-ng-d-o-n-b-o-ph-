import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from joblib import load
from tkinter import messagebox

# Load dữ liệu
df = pd.read_csv('train.csv')

# Mã hóa các thuộc tính phân loại
label_encoders = {}
categorical_features = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'MTRANS', 'CAEC', 'CALC', 'SCC']
for column in categorical_features:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# Mã hóa nhãn đầu ra
le_target = LabelEncoder()
df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])

# Chia dữ liệu
X = df.drop('NObeyesdad', axis=1).values
y = df['NObeyesdad'].values

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X = scaler.fit_transform(X)

try:
    model_svm = load('svm_obesity_model.joblib')
    model_rf = load('rf_obesity_model.joblib')
    model_xgb = load('xgboost_obesity_model.joblib')
except:
    print("Không tìm thấy mô hình. Hãy train bằng GUI_MASTER.py trước.")

from tkinter import *
from tkinter import ttk
import tkinter as tk

def Train():
    root = tk.Tk()
    root.geometry("1400x900+50+5")
    root.title("Hệ thống dự đoán béo phì")
    root.configure(background="grey")
    
    Gender = tk.StringVar()
    Age = tk.IntVar()
    Height = tk.IntVar()
    Weight = tk.IntVar()
    family_history_with_overweight = tk.StringVar()
    FAVC = tk.StringVar()
    FCVC= tk.IntVar()
    NCP= tk.IntVar()
    CAEC = tk.StringVar()
    SMOKE = tk.StringVar()
    CH2O = tk.IntVar()
    SCC = tk.StringVar()
    FAF = tk.IntVar()
    TUE = tk.IntVar()
    CALC = tk.StringVar()
    MTRANS = tk.StringVar()

    # ===================================================================================================================
    def get_result_text(pred):
        if pred == 1:
            return ("Cân nặng bình thường",
                    "1) Duy trì chế độ ăn cân bằng, nhiều rau, hoa quả, thịt nạc và ngũ cốc.\n"
                    "2) Tập thể dục đều đặn (ít nhất 150 phút/tuần).")
        elif pred == 0:
            return ("Thiếu cân",
                    "1) Ăn thực phẩm giàu dinh dưỡng như bơ, hạt, thịt nạc.\n"
                    "2) Không bỏ bữa, đảm bảo calo đầy đủ.\n"
                    "3) Tập thể dục tăng cơ.")
        elif pred == 4:
            return ("Thừa cân",
                    "1) Kiểm soát khẩu phần ăn.\n"
                    "2) Tập thể dục aerobic như đi bộ, bơi, đạp xe.\n"
                    "3) Hạn chế đồ ngọt, bia rượu.")
        elif pred == 2:
            return ("Béo phì độ I",
                    "1) Giảm cân từ từ với chế độ ăn hợp lý.\n"
                    "2) Kết hợp tập aerobic và tập tạ.\n"
                    "3) Theo dõi sức khỏe định kỳ.")
        elif pred == 3:
            return ("Béo phì độ II",
                    "1) Tham khảo bác sĩ dinh dưỡng.\n"
                    "2) Theo dõi đường huyết, mỡ máu.\n"
                    "3) Có thể cần dùng thuốc hoặc phẫu thuật nếu cần.")
        else:
            return ("Không xác định", "Không có lời khuyên.")

    def Detect():
        e1= Gender.get()
        if e1=="Nam":
            e1=1
        else:
            e1=0
        
        e2=Age.get()
        e3=Height.get()
        e4=Weight.get()
        
        e5=family_history_with_overweight.get() 
        if e5=="Có":
            e5=1
        else:
            e5=0
        
        e6=FAVC.get()
        if e6=="Có":
            e6=0
        else:
            e6=1
        
        e7=FCVC.get()
        e8=NCP.get()
        
        e9=CAEC.get()
        if e9=="Thỉnh thoảng":
            e9=1
        elif e9=="Thường xuyên":
            e9=2
        elif e9=="Luôn luôn":
            e9=3
        else:
            e9=0
        
        e10=SMOKE.get()
        if e10=="Có":
            e10=1
        else:
            e10=0
        
        e11=CH2O.get()
        
        e12=SCC.get()
        if e12=="Có":
            e12=1
        else:
            e12=0
        
        e13=FAF.get()
        e14=TUE.get()
        
        e15=CALC.get()
        if e15=="Thỉnh thoảng":
            e15=1
        elif e15=="Thường xuyên":
            e15=2
        elif e15=="Không":
            e15=0
        else:
            e15=3
        
        e16=MTRANS.get()
        if e16=="Xe buýt/công cộng":
            e16=0
        elif e16=="Đi bộ":
            e16=1
        elif e16=="Ô tô":
            e16=2
        elif e16=="Xe máy":
            e16=3
        else:
            e16=4
        
        new_sample = np.array([[e1, e2, e3, e4, e5, e6, e7, e8, e9,e10, e11, e12, e13,e14, e15, e16]])
        new_sample = scaler.transform(new_sample)

        # Dự đoán bằng cả 3 mô hình
        pred_svm = model_svm.predict(new_sample)[0]
        pred_rf = model_rf.predict(new_sample)[0]
        pred_xgb = model_xgb.predict(new_sample)[0]

        results = {
            "SVM": pred_svm,
            "Random Forest": pred_rf,
            "XGBoost": pred_xgb
        }

        # Hiển thị kết quả
        y_pos = 450
        for model_name, pred in results.items():
            label_text, advice = get_result_text(pred)
            color = "green" if label_text=="Cân nặng bình thường" else "red" if "Béo phì" in label_text or "Thừa cân" in label_text else "black"

            label = tk.Label(root, text=f"{model_name}: {label_text}", 
                             background=color,
                             foreground="white", font=('times', 18, 'bold'),
                             width=50, borderwidth=2, relief='solid')
            label.place(x=200, y=y_pos)

            label_l1 = tk.Label(root, text=f"Lời khuyên:\n{advice}", font=("Times New Roman", 10),
                                background="white", borderwidth=2, relief='solid', fg="red", padx=5, pady=5, justify="left")
            label_l1.place(x=200, y=y_pos+50)

            y_pos += 160  # dịch xuống để tránh đè

    # ============================ Giao diện nhập dữ liệu ============================
    l1=tk.Label(root,text="Giới tính",background="black",fg='white',font=('times', 18, ' bold '),width=20,bd=5)
    l1.place(x=5,y=50)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = Gender)
    monthchoosen['values'] = ('Nam','Nữ')
    monthchoosen.place(x=400,y=50)

    l2=tk.Label(root,text="Tuổi",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l2.place(x=5,y=100)
    Age=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=Age)
    Age.place(x=400,y=100)

    l4=tk.Label(root,text="Chiều cao (m)",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l4.place(x=5,y=150)
    Height=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=Height)
    Height.place(x=400,y=150)

    l5=tk.Label(root,text="Cân nặng (kg)",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l5.place(x=5,y=200)
    Weight=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=Weight)
    Weight.place(x=400,y=200)

    l6=tk.Label(root,text="Tiền sử béo phì gia đình",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l6.place(x=5,y=250)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = family_history_with_overweight)
    monthchoosen['values'] = ('Có','Không')
    monthchoosen.place(x=400,y=250)

    l7=tk.Label(root,text="Ăn nhiều thức ăn nhanh",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l7.place(x=5,y=300)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = FAVC)
    monthchoosen['values'] = ('Có','Không')
    monthchoosen.place(x=400,y=300)

    l8=tk.Label(root,text="Số bữa rau mỗi ngày",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l8.place(x=5,y=350)
    FCVC=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=FCVC)
    FCVC.place(x=400,y=350)

    l9=tk.Label(root,text="Số bữa chính/ngày",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l9.place(x=5,y=400)
    NCP=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=NCP)
    NCP.place(x=400,y=400)

    l10=tk.Label(root,text="Ăn vặt",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l10.place(x=700,y=50)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = CAEC)
    monthchoosen['values'] = ('Thỉnh thoảng','Thường xuyên','Luôn luôn','Không')
    monthchoosen.place(x=1100,y=50)

    l11=tk.Label(root,text="Hút thuốc",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l11.place(x=700,y=100)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = SMOKE)
    monthchoosen['values'] = ('Có','Không')
    monthchoosen.place(x=1100,y=100)

    l12=tk.Label(root,text="Lượng nước uống (lít/ngày)",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l12.place(x=700,y=150)
    CH2O=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=CH2O)
    CH2O.place(x=1100,y=150)

    l13=tk.Label(root,text="Theo dõi calo",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l13.place(x=700,y=200)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = SCC)
    monthchoosen['values'] = ('Có','Không')
    monthchoosen.place(x=1100,y=200)

    l14=tk.Label(root,text="Hoạt động thể chất (giờ/tuần)",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l14.place(x=700,y=250)
    FAF=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=FAF)
    FAF.place(x=1100,y=250)

    l15=tk.Label(root,text="Thời gian trước màn hình (giờ/ngày)",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l15.place(x=700,y=300)
    TUE=tk.Entry(root,bd=2,width=10,font=("TkDefaultFont", 18),textvar=TUE)
    TUE.place(x=1100,y=300)

    l16=tk.Label(root,text="Uống rượu",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l16.place(x=700,y=350)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = CALC)
    monthchoosen['values'] = ('Không','Thường xuyên','Thỉnh thoảng','Luôn luôn')
    monthchoosen.place(x=1100,y=350)

    l17=tk.Label(root,text="Phương tiện di chuyển",background="black",fg='white',font=('times', 18, ' bold '),width=20)
    l17.place(x=700,y=400)
    monthchoosen = ttk.Combobox(root, width = 20, textvariable = MTRANS)
    monthchoosen['values'] = ('Xe buýt/công cộng','Đi bộ','Ô tô','Xe máy','Xe đạp')
    monthchoosen.place(x=1100,y=400)

    button1 = tk.Button(root,text="Dự đoán",command=Detect,font=('times', 18, ' bold '),width=10)
    button1.place(x=600,y=500)

    root.mainloop()

Train()
