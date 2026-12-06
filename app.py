from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


# Thiết lập tiêu đề, biểu tượng và bố cục rộng cho trang Streamlit.
st.set_page_config(
    page_title="Mạng xã hội và thời gian học",
    page_icon="📚",
    layout="wide",
)


# Đọc file CSV nằm cùng thư mục với app.py; cache để không đọc lại mỗi lần app chạy lại.
@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "hi.csv"
    return pd.read_csv(csv_path)


# Phần giới thiệu ứng dụng.
st.title("📚 Mạng xã hội và thời gian học tập")
st.write(
    "Khám phá mối quan hệ giữa thời gian sử dụng mạng xã hội, thời gian học "
    "và kết quả thi của học sinh."
)

# Tải dữ liệu và báo lỗi rõ ràng nếu thiếu file hoặc thiếu cột cần phân tích.
try:
    data = load_data()
except FileNotFoundError:
    st.error("Không tìm thấy hi.csv. Hãy đặt file hi.csv cùng thư mục với app.py.")
    st.stop()

required_columns = {
    "student_id",
    "social_media_hours",
    "study_hours_per_day",
    "exam_score",
}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    st.error(f"hi.csv thiếu các cột bắt buộc: {', '.join(sorted(missing_columns))}")
    st.stop()

# Bộ lọc cho phép chọn khoảng giờ dùng mạng xã hội muốn xem.
st.sidebar.header("Bộ lọc")
min_social, max_social = float(data["social_media_hours"].min()), float(
    data["social_media_hours"].max()
)
social_range = st.sidebar.slider(
    "Số giờ dùng mạng xã hội mỗi ngày",
    min_value=min_social,
    max_value=max_social,
    value=(min_social, max_social),
    step=0.1,
)

# Chỉ giữ các học sinh có thời gian mạng xã hội nằm trong khoảng đã chọn.
filtered = data.loc[
    data["social_media_hours"].between(social_range[0], social_range[1])
].copy()
if filtered.empty:
    st.warning("Không có dữ liệu phù hợp với bộ lọc.")
    st.stop()

# Tính các số liệu tóm tắt để hiển thị trên đầu trang.
social_mean = filtered["social_media_hours"].mean()
study_mean = filtered["study_hours_per_day"].mean()
exam_mean = filtered["exam_score"].mean()
corr = filtered["social_media_hours"].corr(filtered["study_hours_per_day"])

# Hiển thị các chỉ số tổng quan của nhóm dữ liệu hiện đang được lọc.
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Số học sinh", f"{len(filtered):,}")
metric2.metric("Giờ mạng xã hội TB/ngày", f"{social_mean:.2f}")
metric3.metric("Giờ học TB/ngày", f"{study_mean:.2f}")
metric4.metric("Tương quan MXH - học", f"{corr:.3f}" if pd.notna(corr) else "N/A")

st.caption(
    "Tương quan gần -1 thể hiện xu hướng ngược chiều; gần +1 thể hiện xu hướng "
    "cùng chiều; gần 0 thể hiện mối liên hệ tuyến tính yếu. Tương quan không "
    "chứng minh quan hệ nhân quả."
)

# Hai biểu đồ được đặt cạnh nhau: xu hướng liên hệ và so sánh giờ học theo nhóm.
left, right = st.columns(2)
with left:
    # Biểu đồ phân tán cho thấy từng học sinh; đường đỏ thể hiện xu hướng tuyến tính.
    st.subheader("Mạng xã hội và thời gian học")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(
        data=filtered,
        x="social_media_hours",
        y="study_hours_per_day",
        scatter_kws={"alpha": 0.35},
        line_kws={"color": "red"},
        ax=ax,
    )
    ax.set_xlabel("Giờ mạng xã hội/ngày")
    ax.set_ylabel("Giờ học/ngày")
    ax.set_title("Mỗi điểm tương ứng một học sinh")
    st.pyplot(fig)
    plt.close(fig)

with right:
    # Chia thời gian mạng xã hội thành ba nhóm để so sánh giờ học trung bình.
    st.subheader("Thời gian học theo nhóm sử dụng")
    bins = [-float("inf"), 2, 4, float("inf")]
    labels = ["Dưới 2 giờ", "2 đến dưới 4 giờ", "Từ 4 giờ trở lên"]
    filtered["nhom_mxh"] = pd.cut(
        filtered["social_media_hours"], bins=bins, labels=labels
    )
    group_summary = (
        filtered.groupby("nhom_mxh", observed=True)
        .agg(
            so_hoc_sinh=("student_id", "count"),
            gio_hoc_tb=("study_hours_per_day", "mean"),
            diem_thi_tb=("exam_score", "mean"),
        )
        .round(2)
    )
    st.bar_chart(group_summary["gio_hoc_tb"])

# Huấn luyện hồi quy tuyến tính để ước tính giờ học từ giờ mạng xã hội.
# Chỉ chạy khi có đủ dữ liệu và biến đầu vào có nhiều hơn một giá trị.
st.subheader("Hồi quy tuyến tính: dự đoán giờ học từ giờ mạng xã hội")
if len(filtered) >= 5 and filtered["social_media_hours"].nunique() > 1:
    X = filtered[["social_media_hours"]]
    y = filtered["study_hours_per_day"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result1, result2, result3 = st.columns(3)
    result1.metric("Hệ số góc", f"{model.coef_[0]:.3f}")
    result2.metric("R² trên tập kiểm tra", f"{r2_score(y_test, predictions):.3f}")
    result3.metric("Sai số tuyệt đối TB (giờ)", f"{mean_absolute_error(y_test, predictions):.3f}")
    st.write(
        f"Mô hình ước tính mỗi giờ mạng xã hội tăng thêm đi cùng với "
        f"{model.coef_[0]:.3f} giờ học thay đổi. Đây là mô hình đơn giản, "
        "không kiểm soát các yếu tố khác."
    )
else:
    st.info("Cần ít nhất 5 học sinh và có sự thay đổi về giờ mạng xã hội để chạy hồi quy.")

# Cho phép mở rộng để xem các dòng dữ liệu đang được dùng và điểm thi trung bình.
with st.expander("Xem dữ liệu đã lọc"):
    st.dataframe(filtered, use_container_width=True)
    st.write(f"Điểm thi trung bình trong nhóm: **{exam_mean:.2f}**")
