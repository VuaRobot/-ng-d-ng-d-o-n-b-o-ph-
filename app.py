import streamlit as st
import pandas as pd
import numpy as np
from joblib import load

# --- TẢI MÔ HÌNH VÀ BỘ XỬ LÝ ---
try:
    model_rf = load("rf_obesity_model.joblib")
    model_svm = load("svm_obesity_model.joblib")
    model_xg = load("xgboost_obesity_model.joblib")
    
    scaler = load("scaler.joblib")
    label_encoders = load("label_encoders.joblib")
    le_target = load("le_target.joblib")
    
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = True 
    
    st.success("Đã tải thành công 3 mô hình (RF, SVM, XGB) và các bộ xử lý!")

except FileNotFoundError as e:
    st.error(f"Lỗi: Không tìm thấy file model: {e.filename}")
    st.error("Vui lòng đảm bảo bạn đã chạy training cho CẢ 3 MÔ HÌNH và các file .joblib nằm cùng thư mục app.py")
    st.session_state.models_loaded = False
except Exception as e:
    st.error(f"Lỗi nghiêm trọng khi tải mô hình: {e}")
    st.session_state.models_loaded = False

# --- DANH SÁCH CỘT (PHẢI KHỚP VỚI LÚC TRAIN) ---
FEATURE_COLUMNS = [
    'Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight',
    'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE',
    'CALC', 'MTRANS'
]

CATEGORICAL_FEATURES = [
    'Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 
    'MTRANS', 'CAEC', 'SCC', 'CALC'
]

# --- CÁC BỘ DỊCH (VI -> EN) ĐỂ CHO MODEL HIỂU ---
map_gender = {"Nam": "Male", "Nữ": "Female"}
map_yes_no = {"Có": "yes", "Không": "no"}
map_caec_calc = {
    "Không": "no",
    "Thỉnh thoảng": "Sometimes",
    "Thường xuyên": "Frequently",
    "Luôn luôn": "Always"
}
map_mtrans = {
    "Ô tô": "Automobile",
    "Xe máy": "Motorbike",
    "Xe đạp": "Bike",
    "Phương tiện công cộng": "Public_Transportation",
    "Đi bộ": "Walking"
}

# --- GIAO DIỆN WEB (Đã dịch) ---
st.set_page_config(layout="wide", page_title="Dự đoán Béo phì")
st.title("Hệ thống dự đoán béo phì sử dụng Machine Learning 🩺")

col1, col2, col3 = st.columns(3)
with col1:
    st.header("Thông tin cá nhân")
    # Lấy input Tiếng Việt từ người dùng
    Gender_vi = st.selectbox("Giới tính", options=["Nam", "Nữ"], key="Gender")
    Age = st.number_input("Tuổi", min_value=1, max_value=120, value=25, key="Age")
    Height = st.number_input("Chiều cao (mét)", min_value=1.0, max_value=2.5, value=1.70, format="%.2f", key="Height")
    Weight = st.number_input("Cân nặng (kg)", min_value=30.0, max_value=250.0, value=70.0, format="%.1f", key="Weight")
    family_history_vi = st.selectbox("Tiền sử gia đình béo phì?", options=["Có", "Không"], key="family_history")

with col2:
    st.header("Thói quen ăn uống")
    FAVC_vi = st.selectbox("Ăn thực phẩm calo cao thường xuyên? (FAVC)", options=["Có", "Không"], key="FAVC")
    
    # CẬP NHẬT: Thêm format="%.0f" và step=1.0
    FCVC = st.number_input("Tần suất ăn rau (1=Không bao giờ, 2=Đôi khi, 3=Luôn luôn)", 
                            min_value=1.0, max_value=3.0, value=2.0, step=1.0, format="%.0f", key="FCVC")
    
    # NCP có thể là số lẻ (vd: 2.5 bữa) nên giữ step=0.5
    NCP = st.number_input("Số bữa ăn chính trong ngày (1-4)", 
                           min_value=1.0, max_value=4.0, value=3.0, step=0.5, key="NCP")
    
    CAEC_vi = st.selectbox("Ăn vặt giữa bữa? (CAEC)", options=["Không", "Thỉnh thoảng", "Thường xuyên", "Luôn luôn"], key="CAEC")
    CALC_vi = st.selectbox("Tần suất uống rượu/bia? (CALC)", options=["Không", "Thỉnh thoảng", "Thường xuyên", "Luôn luôn"], key="CALC")
    
with col3:
    st.header("Thói quen sinh hoạt")
    SMOKE_vi = st.selectbox("Hút thuốc?", options=["Có", "Không"], key="SMOKE")
    
    # CẬP NHẬT: Thêm format="%.0f" và step=1.0
    CH2O = st.number_input("Uống nước (lít/ngày) (1=Dưới 1L, 2=1-2L, 3=Hơn 2L)", 
                           min_value=1.0, max_value=3.0, value=2.0, step=1.0, format="%.0f", key="CH2O")
    
    SCC_vi = st.selectbox("Theo dõi calo tiêu thụ? (SCC)", options=["Có", "Không"], key="SCC")
    
    # CẬP NHẬT: Thêm giải thích, format="%.0f" và step=1.0
    FAF = st.number_input("Tần suất vận động (0=Không, 1=1-2 ngày/tuần, 2=2-3 ngày/tuần, 3=4-5 ngày/tuần)", 
                          min_value=0.0, max_value=3.0, value=1.0, step=1.0, format="%.0f", key="FAF")
    
    # CẬP NHẬT: Thêm giải thích, format="%.0f" và step=1.0
    TUE = st.number_input("Thời gian dùng thiết bị điện tử (0=0-2 giờ, 1=3-5 giờ, 2=Hơn 5 giờ)", 
                          min_value=0.0, max_value=2.0, value=1.0, step=1.0, format="%.0f", key="TUE")
    
    MTRANS_vi = st.selectbox("Phương tiện di chuyển chính?", options=["Ô tô", "Xe máy", "Xe đạp", "Phương tiện công cộng", "Đi bộ"], key="MTRANS")
# --- NÚT DỰ ĐOÁN VÀ XỬ LÝ (Đã cập nhật) ---
st.divider()

if st.session_state.models_loaded:
    if st.button("Dự đoán", use_container_width=True, type="primary"):
        
        try:
            # 1. DỊCH NGƯỢC TỪ TIẾNG VIỆT SANG TIẾNG ANH
            Gender_en = map_gender[Gender_vi]
            family_history_en = map_yes_no[family_history_vi]
            FAVC_en = map_yes_no[FAVC_vi]
            CAEC_en = map_caec_calc[CAEC_vi]
            CALC_en = map_caec_calc[CALC_vi]
            SMOKE_en = map_yes_no[SMOKE_vi]
            SCC_en = map_yes_no[SCC_vi]
            MTRANS_en = map_mtrans[MTRANS_vi]

            # 2. Thu thập dữ liệu (phiên bản Tiếng Anh)
            input_data = {
                'Gender': Gender_en, 'Age': Age, 'Height': Height, 'Weight': Weight,
                'family_history_with_overweight': family_history_en, 'FAVC': FAVC_en,
                'FCVC': FCVC, 'NCP': NCP, 'CAEC': CAEC_en, 'SMOKE': SMOKE_en, 'CH2O': CH2O,
                'SCC': SCC_en, 'FAF': FAF, 'TUE': TUE, 'CALC': CALC_en, 'MTRANS': MTRANS_en
            }

            # 3. Chuyển thành DataFrame
            input_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
            processing_df = input_df.copy()

            # 4. Tiền xử lý dữ liệu (LabelEncode và Scale)
            for col in CATEGORICAL_FEATURES:
                le = label_encoders[col]
                processing_df[col] = le.transform(processing_df[col])
            
            input_scaled = scaler.transform(processing_df)

            # 5. Dự đoán với CẢ 3 MÔ HÌNH
            pred_rf_encoded = model_rf.predict(input_scaled)
            pred_svm_encoded = model_svm.predict(input_scaled)
            pred_xg_encoded = model_xg.predict(input_scaled)
            
            # 6. Giải mã cả 3 kết quả
            pred_rf_human = le_target.inverse_transform(pred_rf_encoded)[0]
            pred_svm_human = le_target.inverse_transform(pred_svm_encoded)[0]
            pred_xg_human = le_target.inverse_transform(pred_xg_encoded)[0]

            # 7. Hiển thị cả 3 kết quả
            st.subheader("Kết quả dự đoán từ 3 mô hình:")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                st.metric(label="Mô hình Random Forest (RF)", value=pred_rf_human)
                if "Obesity" in pred_rf_human:
                    st.error("Nguy cơ béo phì", icon="🚨")
                elif "Overweight" in pred_rf_human:
                    st.warning("Thừa cân", icon="⚠️")
                else:
                    st.success("Bình thường/Thiếu cân", icon="✅")

            with res_col2:
                st.metric(label="Mô hình Support Vector (SVM)", value=pred_svm_human)
                if "Obesity" in pred_svm_human:
                    st.error("Nguy cơ béo phì", icon="🚨")
                elif "Overweight" in pred_svm_human:
                    st.warning("Thừa cân", icon="⚠️")
                else:
                    st.success("Bình thường/Thiếu cân", icon="✅")

            with res_col3:
                st.metric(label="Mô hình XGBoost (XG)", value=pred_xg_human)
                if "Obesity" in pred_xg_human:
                    st.error("Nguy cơ béo phì", icon="🚨")
                elif "Overweight" in pred_xg_human:
                    st.warning("Thừa cân", icon="⚠️")
                else:
                    st.success("Bình thường/Thiếu cân", icon="✅")

        except Exception as e:
            st.error(f"Lỗi trong quá trình xử lý hoặc dự đoán: {e}")
            st.error("Vui lòng kiểm tra lại dữ liệu đầu vào.")
else:
    st.warning("Mô hình chưa được tải. Không thể thực hiện dự đoán.")