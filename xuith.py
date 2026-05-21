import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# CẤU HÌNH TRANG & TIÊU ĐỀ
# ==========================================
st.set_page_config(page_title="Precision Agriculture", layout="wide", page_icon="🌱")

st.title("🌱 Precision Agriculture: Dự Báo Năng Suất Cây Trồng (Mô Phỏng)")
st.markdown("""
**Đề tài NCKH:** Precision Agriculture + Drone cho Dự báo Năng suất Cây trồng.  
**Mục tiêu:** Xây dựng Dashboard tích hợp Sensor ảo, Drone 3D và AI dự báo năng suất.
""")

# ==========================================
# PHẦN 1: CẤU HÌNH MÔ PHỎNG
# ==========================================
st.sidebar.header("⚙️ Tham số mô phỏng")

n_days = st.sidebar.slider("Số ngày mô phỏng", 50, 150, 100)
base_temp = st.sidebar.slider("Nhiệt độ trung bình (°C)", 15, 35, 25)
temp_std = st.sidebar.slider("Độ lệch chuẩn nhiệt độ", 1, 5, 3)
moist_min, moist_max = st.sidebar.slider("Khoảng độ ẩm đất (%)", 0, 100, (20, 40))

# ==========================================
# PHẦN 2: Precision Agriculture CORE – MÔ PHỎNG
# ==========================================
@st.cache_data
def generate_simulation_data(days, temp_avg, temp_std, m_min, m_max):
    np.random.seed(42)

    days_arr = np.arange(1, days + 1)

    # Sensor ảo
    temperature = np.random.normal(temp_avg, temp_std, days)
    soil_moisture = np.random.uniform(m_min, m_max, days)

    # --- SỬA LỖI LOGIC SINH TRƯỞNG Ở ĐÂY ---
    # Giả lập mức độ ảnh hưởng của môi trường đến sự phát triển (Growth Factor)
    # Cây phát triển tốt nhất quanh 26 độ C và độ ẩm 60%
    temp_factor = np.exp(-0.5 * ((temperature - 26) / 5)**2)
    moist_factor = np.exp(-0.5 * ((soil_moisture - 60) / 20)**2)
    
    # Sinh trưởng hàng ngày nay đã bị tác động trực tiếp bởi Nhiệt độ và Độ ẩm
    daily_growth = 1.5 * temp_factor * moist_factor + np.random.normal(0.1, 0.05, days)
    daily_growth = np.maximum(daily_growth, 0.05) # Luôn có tăng trưởng nhẹ
    
    biomass = np.cumsum(daily_growth)

    # Drone ảo – NDVI (chỉ số sức khỏe dựa trên biomass)
    max_b = biomass.max()
    ndvi = np.clip(biomass / max_b, 0, 1)
    ndvi = ndvi + np.random.normal(0, 0.03, days)
    ndvi = np.clip(ndvi, 0, 1)

    df = pd.DataFrame({
        'Day': days_arr,
        'Temperature': temperature,
        'SoilMoisture': soil_moisture,
        'Biomass': biomass,
        'NDVI': ndvi
    })
    return df


df = generate_simulation_data(n_days, base_temp, temp_std, moist_min, moist_max)

# Download dữ liệu nhanh
csv_sidebar = df.to_csv(index=False).encode('utf-8')
st.sidebar.markdown("---")
st.sidebar.download_button("📥 Tải dữ liệu (.csv)", csv_sidebar, "simulation_data.csv", "text/csv")

# ==========================================
# PHẦN 3: DASHBOARD
# ==========================================
tab1, tab2, tab3 = st.tabs(
    ["📊 Dashboard Giám sát", "🤖 AI Dự Báo", "🚁 Thiết kế Drone"]
)

# =========================================================
# TAB 1 – DASHBOARD
# =========================================================
with tab1:
    col1, col2 = st.columns([1, 1])

    # ---------- DRONE VIEW ----------
    with col1:
        st.subheader("1. Drone View (NDVI & RGB)")
        selected_day = st.slider("Chọn ngày quan sát:", 1, n_days, n_days)
        day_data = df[df['Day'] == selected_day].iloc[0]

        view_type = st.radio(
            "Chế độ hiển thị:",
            ["NDVI (Sức khỏe cây)", "RGB (Màu thực tế)"],
            horizontal=True
        )

        matrix_size = 50
        base_val = day_data['NDVI']

        field_matrix = np.random.normal(base_val, 0.05, (matrix_size, matrix_size))
        for r in range(matrix_size):
            if r % 6 == 0:
                field_matrix[r, :] *= 0.5
        field_matrix = np.clip(field_matrix, 0, 1)

        if view_type == "NDVI (Sức khỏe cây)":
            fig_map = px.imshow(
                field_matrix, color_continuous_scale='RdYlGn',
                zmin=0, zmax=1,
                title=f"Bản đồ NDVI Ngày {selected_day} (TB: {base_val:.2f})"
            )
        else:
            fig_map = px.imshow(
                field_matrix, color_continuous_scale='YlGn',
                zmin=0, zmax=1,
                title=f"Ảnh RGB Ngày {selected_day}"
            )

        fig_map.update_xaxes(showticklabels=False)
        fig_map.update_yaxes(showticklabels=False)
        st.plotly_chart(fig_map, use_container_width=True)

    # ---------- BIỂU ĐỒ ----------
    with col2:
        st.subheader("2. Giám sát Môi trường")
        fig_env = go.Figure()
        fig_env.add_trace(go.Scatter(x=df['Day'], y=df['Temperature'], name='Nhiệt độ (°C)'))
        fig_env.add_trace(go.Scatter(x=df['Day'], y=df['SoilMoisture'], name='Độ ẩm (%)'))
        fig_env.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_env, use_container_width=True)

        st.subheader("3. Sinh trưởng (Biomass)")
        fig_bio = go.Figure()
        fig_bio.add_trace(go.Scatter(x=df['Day'], y=df['Biomass'],
                                     name='Biomass (g)', fill='tozeroy'))
        fig_bio.add_vline(x=selected_day, line_dash="dash",
                          annotation_text="Ngày hiện tại")
        fig_bio.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_bio, use_container_width=True)

    # ---------- BẢNG ----------
    st.markdown("---")
    st.subheader("4. Bảng dữ liệu")

    row_display = day_data.to_frame().T
    row_display.columns = ["Ngày", "Nhiệt độ (°C)",
                           "Độ ẩm đất (%)", "Sinh khối (g)", "NDVI"]
    st.table(row_display)

    st.markdown("##### 📋 Dữ liệu toàn bộ")
    st.dataframe(df, use_container_width=True)

# =========================================================
# TAB 2 – AI DỰ BÁO (SỬA LẠI LOGIC DỰ BÁO GROWTH)
# =========================================================
with tab2:
    st.header("🤖 Mô hình AI Dự Báo Năng Suất (Random Forest)")

    df_ai = df.copy()
    
    # --- THAY ĐỔI TARGET Ở ĐÂY ---
    # Thay vì dự báo tổng Biomass ngày mai (làm AI lười nhác chỉ copy Biomass hôm nay)
    # Ta tính Delta (sự tăng trưởng mỗi ngày) để AI học cách Nhiệt độ & Độ ẩm ảnh hưởng thế nào
    df_ai['Growth_Rate'] = df_ai['Biomass'].diff().shift(-1).ffill()

    features = ['Temperature', 'SoilMoisture', 'NDVI', 'Biomass']
    target = 'Growth_Rate'

    X = df_ai[features]
    y = df_ai[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    col_ai1, col_ai2 = st.columns(2)

    # ===== CỘT TRÁI =====
    with col_ai1:
        st.success(
            f"**Kết quả huấn luyện (Dự đoán mức tăng trưởng):**\n\n"
            f"- RMSE: {rmse:.4f} g/ngày\n"
            f"- R²: {r2:.4f}"
        )

        # ---- FEATURE IMPORTANCE ----
        importances = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        })

        # Chuẩn hóa về %
        importances['Importance (%)'] = importances['Importance'] * 100
        importances = importances.sort_values(by='Importance (%)')

        fig_imp = go.Figure(
            go.Bar(
                x=importances['Importance (%)'],
                y=importances['Feature'],
                orientation='h',
                text=importances['Importance (%)'].round(2).astype(str) + " %",
                textposition='outside'
            )
        )

        fig_imp.update_layout(
            title="Mức độ ảnh hưởng của các biến (%)",
            xaxis_title="Importance (%)",
            yaxis_title="Biến đầu vào",
            margin=dict(l=40, r=40, t=40, b=40)
        )

        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("##### 📊 Giá trị Feature Importance")
        st.dataframe(
            importances.sort_values(by='Importance (%)', ascending=False),
            use_container_width=True
        )

    # ===== CỘT PHẢI – WHAT IF =====
    with col_ai2:
        st.write("### 🔮 Dự báo What-if")

        in_temp = st.slider(
            "Giả định Nhiệt độ (°C)",
            10, 40, int(day_data['Temperature'])
        )
        in_moist = st.slider(
            "Giả định Độ ẩm (%)",
            0, 100, int(day_data['SoilMoisture'])
        )
        in_ndvi = st.slider(
            "Giả định NDVI hiện tại",
            0.0, 1.0, float(day_data['NDVI'])
        )
        in_bio = st.number_input(
            "Biomass hiện tại (g)",
            value=float(day_data['Biomass'])
        )

        input_data = pd.DataFrame(
            [[in_temp, in_moist, in_ndvi, in_bio]],
            columns=features
        )

        # Dự báo mức độ phát triển (Delta)
        pred_growth = model.predict(input_data)[0]
        # Tính Biomass ngày mai = Biomass hiện tại + Mức phát triển
        pred_val = in_bio + pred_growth

        st.metric(
            "Dự báo Biomass ngày mai",
            f"{pred_val:.2f} g",
            delta=f"{pred_growth:+.2f} g (tăng trưởng)"
        )
        
        st.info("💡 **Giải thích thuật toán:** AI hiện tại được huấn luyện để dự báo **Tốc độ sinh trưởng mỗi ngày (Growth Rate)** dựa trên Nhiệt độ và Độ ẩm, thay vì sao chép mù quáng tổng khối lượng. Nhờ vậy, biểu đồ ảnh hưởng biến số đã phản ánh đúng thực tế khoa học Nông nghiệp.")

# =========================================================
# TAB 3 – THIẾT KẾ PHẦN CỨNG: DRONE
# =========================================================
with tab3:
    st.header("🚁 Thiết kế Phần cứng – Drone thu thập dữ liệu")

    st.markdown("""
    TAB này trình bày **thiết kế Drone phù hợp đề tài Precision Agriculture + Drone + Dự báo năng suất**.  
    Nội dung gồm: **hình ảnh drone** và **danh sách linh kiện phần cứng**.
    """)

    # ===============================
    # 1. HIỂN THỊ ẢNH DRONE
    # ===============================
    st.subheader("📸 Hình ảnh Drone 3D")

    uploaded_img = st.file_uploader(
        "Tải ảnh Drone (Render 3D / Ảnh mô hình):",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_img:
        st.image(uploaded_img,
                 caption="Drone thu thập dữ liệu nông nghiệp – Mô hình 3D",
                 use_container_width=True)
    else:
        st.info("⬆️ Vui lòng tải ảnh Drone để hiển thị.")

    st.markdown("---")

    # ===============================
    # 2. DANH SÁCH LINH KIỆN
    # ===============================
    st.subheader("🧩 Danh sách Linh kiện Phần cứng")

    linh_kien = pd.DataFrame({
        "STT": [1,2,3,4,5,6,7,8,9,10,11],
        "Nhóm": [
            "Khung cơ khí", "Động cơ", "ESC", "Cánh quạt", "Nguồn",
            "Điều khiển bay", "Định vị", "Camera",
            "Truyền thông", "Nguồn phụ", "Phụ kiện"
        ],
        "Linh kiện": [
            "Frame Quadcopter 450 mm",
            "Brushless Motor 2212 – 920KV (x4)",
            "ESC 30A (x4)",
            "Propeller 10×4.5 inch (x4)",
            "Pin LiPo 3S – 5200mAh",
            "Pixhawk / STM32 Flight Controller",
            "GPS + Compass Module",
            "Camera RGB + Multispectral",
            "Telemetry 433/915 MHz hoặc WiFi",
            "BEC 5V",
            "Gimbal camera"
        ],
        "Chức năng": [
            "Kết cấu khung đỡ toàn bộ hệ thống",
            "Tạo lực nâng cho drone",
            "Điều khiển tốc độ động cơ",
            "Tạo lực đẩy",
            "Cấp nguồn cho hệ thống",
            "Ổn định và điều khiển chuyến bay",
            "Định vị vị trí bay",
            "Thu ảnh RGB và NDVI",
            "Truyền dữ liệu về trạm",
            "Cấp nguồn ổn định cho camera",
            "Giữ ổn định camera khi bay"
        ]
    })

    st.table(linh_kien)

    st.markdown("---")