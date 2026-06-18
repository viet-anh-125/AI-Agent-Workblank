import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Cấu hình trang Streamlit
st.set_page_config(page_title="Phân Tích AI Agent", page_icon="🤖", layout="wide")
plt.style.use("ggplot")

# 2. Cache dữ liệu để tăng tốc độ load
@st.cache_data
def load_data():
    try:
        expert = pd.read_csv("expert_rated_technological_capability.csv")
        desires = pd.read_csv("domain_worker_desires.csv")
        return expert, desires
    except FileNotFoundError:
        st.error("Không tìm thấy file CSV. Vui lòng kiểm tra lại thư mục chứa file.")
        return None, None
#XỬ LÝ DỮ LIỆU
def process_data(expert, desires):
    cs_keywords = ["Computer", "Software", "Programmer", "Web", "Database", "Information Security", "Network"]
    pattern = "|".join(cs_keywords)
    
    expert_cs = expert[expert["Occupation (O*NET-SOC Title)"].astype(str).str.contains(pattern, case=False, na=False)]
    desires_cs = desires[desires["Occupation (O*NET-SOC Title)"].astype(str).str.contains(pattern, case=False, na=False)]
    
    capacity = expert_cs.groupby("Occupation (O*NET-SOC Title)")["Automation Capacity Rating"].mean()
    desire = desires_cs.groupby("Occupation (O*NET-SOC Title)")["Automation Desire Rating"].mean()
    
    summary = pd.DataFrame({"AI_Capacity": capacity, "Worker_Desire": desire}).dropna()
    summary["Gap"] = summary["AI_Capacity"] - summary["Worker_Desire"]
    summary["Readiness_Score"] = (summary["AI_Capacity"] * 0.6) + (summary["Worker_Desire"] * 0.4)

    # Phân loại cơ hội triển khai AI
    conditions = [
        (summary["AI_Capacity"] >= 3.5) & (summary["Worker_Desire"] >= 3.5),
        (summary["AI_Capacity"] >= 3.5) & (summary["Worker_Desire"] < 3.5),
        (summary["AI_Capacity"] < 3.5) & (summary["Worker_Desire"] >= 3.5),
        (summary["AI_Capacity"] < 3.5) & (summary["Worker_Desire"] < 3.5),
    ]
    choices = ["Deploy Now", "Need Training", "Pilot Project", "Monitor"]
    summary["Opportunity"] = np.select(conditions, choices, default="Monitor")

    return summary

def assign_agent(occ):
    occ_lower = str(occ).lower()
    if "developer" in occ_lower: return "Coding Agent + Code Review Agent"
    if "programmer" in occ_lower: return "Coding Assistant Agent"
    if "test" in occ_lower: return "Testing Agent"
    if "database" in occ_lower: return "Database Optimization Agent"
    if "security" in occ_lower: return "Cyber Security Agent"
    if "network" in occ_lower: return "Network Monitoring Agent"
    return "Project Management Agent"

# 3. Giao diện chính
st.title("Phân Tích & Khuyến Nghị Ứng Dụng AI Agent 🤖")
st.markdown("### Lĩnh vực: Khoa Học Máy Tính (Computer Science)")
st.markdown("Dashboard phân tích khả năng tự động hóa (AI Capacity) và mức độ sẵn sàng của nhân sự (Worker Desire) để đề xuất lộ trình AI.")

expert, desires = load_data()

if expert is not None and desires is not None:
    summary = process_data(expert, desires)
    
    # Tính toán thông số nổi bật
    highest_ready = summary["Readiness_Score"].idxmax()
    highest_gap = summary["Gap"].idxmax()

    st.info(f"""
    🔍 **INSIGHT TỪ DỮ LIỆU**
    • Nghề sẵn sàng ứng dụng AI Agent nhất: **{highest_ready}**
    • Nghề có khoảng cách tự động hóa lớn nhất: **{highest_gap}**
    • AI Capacity trung bình: **{summary['AI_Capacity'].mean():.2f}**
    • Worker Desire trung bình: **{summary['Worker_Desire'].mean():.2f}**
    """)

    # Tổng quan bằng Metrics
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("TB Khả năng AI (Capacity)", round(summary["AI_Capacity"].mean(), 2))
    col2.metric("TB Mong muốn (Desire)", round(summary["Worker_Desire"].mean(), 2))
    col3.metric("Nghề nghiệp Sẵn sàng nhất", highest_ready)
    col4.metric("Khoảng trống lớn nhất", highest_gap)
    st.markdown("---")

    # Chia Tabs cho biểu đồ
    tab1, tab2, tab3 = st.tabs(["📊 Tổng quan Chỉ số", "🧩 Ma trận & Phân cụm", "🚀 Khuyến nghị & Lộ trình"])

    with tab1:
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Mong muốn Tự động hóa")
            fig, ax = plt.subplots(figsize=(8, 6))
            summary["Worker_Desire"].sort_values().plot(kind="barh", ax=ax, color="#348ABD")
            st.pyplot(fig)
            
            st.subheader("Khoảng trống Tự động hóa")
            fig, ax = plt.subplots(figsize=(8, 6))
            summary["Gap"].sort_values().plot(kind="barh", ax=ax, color="#E24A33")
            st.pyplot(fig)

        with col_chart2:
            st.subheader("Mức độ Sẵn sàng (Readiness)")
            fig, ax = plt.subplots(figsize=(8, 6))
            summary["Readiness_Score"].sort_values().plot(kind="barh", ax=ax, color="#988ED5")
            st.pyplot(fig)

            st.subheader("Bản đồ nhiệt (Heatmap)")
            fig, ax = plt.subplots(figsize=(8, 6))
            cax = ax.imshow(summary[["AI_Capacity", "Worker_Desire", "Gap"]], aspect="auto", cmap="YlGnBu")
            plt.colorbar(cax)
            plt.xticks(range(3), ["AI_Capacity", "Worker_Desire", "Gap"])
            plt.yticks(range(len(summary)), summary.index)
            st.pyplot(fig)

    with tab2:
        col_mat1, col_mat2 = st.columns(2)
        
        with col_mat1:
            st.subheader("Ma trận Sẵn sàng")
            fig, ax = plt.subplots(figsize=(10, 8))
            color_map = {"Deploy Now": "green", "Need Training": "orange", "Pilot Project": "blue", "Monitor": "red"}
            colors = summary["Opportunity"].map(color_map)
            
            ax.scatter(summary["Worker_Desire"], summary["AI_Capacity"], c=colors, s=300, alpha=0.7)
            for i, txt in enumerate(summary.index):
                ax.annotate(txt, (summary["Worker_Desire"].iloc[i], summary["AI_Capacity"].iloc[i]), fontsize=8)
            
            ax.axvline(summary["Worker_Desire"].mean(), linestyle="--", color='black', alpha=0.5)
            ax.axhline(summary["AI_Capacity"].mean(), linestyle="--", color='black', alpha=0.5)
            plt.xlabel("Worker Desire"); plt.ylabel("AI Capacity")
            st.pyplot(fig)

        with col_mat2:
            st.subheader("Phân cụm Nghề nghiệp (K-Means)")
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            summary["Cluster"] = kmeans.fit_predict(summary[["AI_Capacity", "Worker_Desire"]])
            
            fig, ax = plt.subplots(figsize=(10, 8))
            scatter = ax.scatter(summary["Worker_Desire"], summary["AI_Capacity"], c=summary["Cluster"], s=300, cmap='viridis', alpha=0.7)
            for i, txt in enumerate(summary.index):
                ax.annotate(txt, (summary["Worker_Desire"].iloc[i], summary["AI_Capacity"].iloc[i]), fontsize=8)
            plt.xlabel("Worker Desire"); plt.ylabel("AI Capacity")
            st.pyplot(fig)

    with tab3:
        st.subheader("Bảng Khuyến nghị AI Agent Từng Vị Trí")
        
        # Tối ưu logic tạo khuyến nghị bằng Pandas thay vì For-loop
        summary["Recommended Agent"] = summary.index.map(assign_agent)
        
        recommend_df = summary[["Recommended Agent", "Opportunity", "Readiness_Score", "Gap"]].copy()
        st.dataframe(recommend_df, use_container_width=True)
        
        col_rec1, col_rec2 = st.columns(2)
        with col_rec1:
            st.subheader("Hệ sinh thái AI Agent")
            agent_count = recommend_df["Recommended Agent"].value_counts()
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.pie(agent_count.values, labels=agent_count.index, autopct="%1.1f%%", startangle=90)
            st.pyplot(fig)

        with col_rec2:
            st.subheader("Lộ trình Triển khai")
            summary["Level"] = pd.cut(summary["Readiness_Score"], bins=[0, 2.5, 3.5, 5], labels=["Low (Monitor)", "Medium (Prepare)", "High (Deploy)"])
            roadmap = summary["Level"].value_counts().sort_index()
            
            fig, ax = plt.subplots(figsize=(8, 6))
            roadmap.plot(kind="bar", ax=ax, color=['#E24A33', '#348ABD', '#988ED5'])
            plt.xlabel("Mức độ Sẵn sàng")
            plt.ylabel("Số lượng chức danh")
            plt.xticks(rotation=0)
            st.pyplot(fig)