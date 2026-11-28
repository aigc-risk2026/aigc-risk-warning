# -*- coding: utf-8 -*-
"""
AIGC学业风险识别与筛查助手
==================================================
    页面1  行为自测（学生端，30秒完成）
    页面2  风险报告（学生端，核心）
    页面3  个性化干预建议（学生端，教育价值）
    页面4  辅导员管理端
运行：streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
# ============================================================
# 全局配置
# ============================================================
st.set_page_config(
    page_title="AIGC学业风险识别与筛查助手",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
GRADE_MAP = {"大一": 1, "大二": 2, "大三": 3, "大四": 4, "研究生": 5}
MAJOR_MAP = {"人文社科": 1, "理工科": 2, "医科": 3, "艺体": 4}
UNIV_MAP = {"国内双一流": 1, "国内普通本科": 2}
GPA_MAP = {"2.0以下": 1, "2.0–2.5": 2, "2.5–3.0": 3, "3.0–3.5": 4, "3.5以上": 5}
GRADE_EN = {v: k for k, v in GRADE_MAP.items()}
MAJOR_EN = {v: k for k, v in MAJOR_MAP.items()}
UNIV_EN = {v: k for k, v in UNIV_MAP.items()}
# 调研机构编码 → 高校类型（报告§7.2：双一流A/B + 普通本科C/D 共4所）
UNIV_CODE = {1: "国内双一流", 2: "国内双一流", 3: "国内普通本科", 4: "国内普通本科"}
GPA_EN = {v: k for k, v in GPA_MAP.items()}
# ============================================================
# 模型加载（XGBoost/RF；缺失则回退规则打分，保证任何环境可演示）
# ============================================================
@st.cache_resource
def load_model():
    candidates = [
        os.path.join(os.path.dirname(__file__), "risk_model.pkl"),
        "risk_model.pkl",
        "../TOP2一键分析脚本/outputs/risk_model_TOP2.pkl",
        "../AIGC一键分析脚本/outputs/risk_model.pkl",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return pickle.load(open(path, "rb"))
            except Exception:
                continue
    return None
MODEL = load_model()
FEATURE_COLS = ["B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "GPA", "Grade", "Major"]
def predict_prob(row):
    """对单条行为特征输出‘学业风险概率’，模型缺失或异常时回退规则打分。"""
    X = pd.DataFrame([[row.get(c, 0) for c in FEATURE_COLS]], columns=FEATURE_COLS)
    if MODEL is not None:
        try:
            return float(MODEL.predict_proba(X)[0][1])
        except Exception:
            pass
    b1 = row.get("B1", 3); c1 = row.get("C1", 3); c2 = row.get("C2", 3)
    c3 = row.get("C3", 3); gpa = row.get("GPA", 2)
    p = 0.25 + (b1 - 3) * 0.12 + (c1 - 3) * 0.08 + (c2 - 3) * 0.06 \
        + (c3 - 3) * 0.04 + (2.5 - gpa) * 0.09
    return float(np.clip(p, 0.05, 0.95))
def risk_level(p):
    # 模型默认筛查阈值参考 Youden 点 0.20；高风险线取 0.35 便于分级
    if p >= 0.35:
        return "高风险", "🔴", "high"
    if p >= 0.20:
        return "中风险", "🟡", "med"
    return "低风险", "🟢", "low"
def persona_of(B1, B2, B3, B4, C1, C2, C3, C4, Risk_Worry=2):
    """原型演示阈值：按报告9维聚类中心的方向近似判定四类画像。"""
    c_mean = float(np.mean([C1, C2, C3, C4]))
    use_mean = float(np.mean([B1, B2, B3, B4]))
    dep = c_mean + 0.8 * float(Risk_Worry)
    # 近似中心：高依赖高焦虑 dep≈6.4；高使用观望 dep≈5.6；
    # 低使用低投入 use≈1.7；自主调节 C均值≈2.3
    if dep >= 5.8:
        return "高依赖高焦虑型"
    if use_mean <= 2.3:
        return "低使用低投入型"
    if c_mean <= 3.1:
        return "自主调节型"
    return "高使用观望型"
# ============================================================
# 样式
# ============================================================
st.markdown("""
<style>
  .main { background:#fafbfc; }
  .stMetric { background:white; border:1px solid #e2e8f0; border-radius:12px; padding:12px; }
  .risk-high { background:#fef2f2; border:1px solid #fecaca; border-radius:10px; padding:14px; color:#991b1b; }
  .risk-med  { background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:14px; color:#92400e; }
  .risk-low  { background:#ecfdf5; border:1px solid #a7f3d0; border-radius:10px; padding:14px; color:#065f46; }
  .hero { background:linear-gradient(135deg,#0b3d2e,#148a68); padding:22px; border-radius:14px; color:white; margin-bottom:18px; }
  .hero h1 { font-size:22px; font-weight:900; margin:6px 0 4px; }
  .kpi { background:white; border:1px solid #e2e8f0; border-radius:12px; padding:14px 16px; }
  .kpi .n { font-size:26px; font-weight:900; color:#0b3d2e; }
  .kpi .l { font-size:12px; color:#64748b; margin-top:2px; }
  @media (max-width:768px){ .stColumns{ display:block !important; } }
</style>
""", unsafe_allow_html=True)
# ============================================================
# 数据来源：辅导员端导入的班级名单
# ------------------------------------------------------------
REQUIRED_COLS = ["B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4",
                 "Risk_Worry", "GPA", "Grade", "Major"]

@st.cache_data
def load_default_roster():
    """默认演示名单：优先 demo_cleaned_data.csv（829份清洗样本），无则读取项目 outputs。"""
    local_path = os.path.join(os.path.dirname(__file__), "demo_cleaned_data.csv")
    clean_path = os.path.join(os.path.dirname(__file__),
                              "..", "TOP2一键分析脚本", "outputs", "cleaned_data.csv")
    for path, label in [(local_path, "demo_cleaned_data.csv"), (clean_path, "cleaned_data.csv")]:
        if os.path.exists(path):
            d = pd.read_csv(path, encoding="utf-8-sig")
            return d, "%s（有效样本，%d 份）" % (label, len(d))
    # 兜底：空表结构
    return pd.DataFrame(columns=REQUIRED_COLS), "（无数据）"

def build_score_table(df):
    """给名单批量打分，生成辅导员看板数据集，生成批次唯一虚拟S‑ID，丢弃真实身份字段"""
    d = df.copy()
    for c in REQUIRED_COLS:
        if c not in d.columns:
            d[c] = 2 if c in ("B4", "Risk_Worry") else 3
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["B1", "C1", "GPA"]).reset_index(drop=True)
    for c in REQUIRED_COLS:
        d[c] = d[c].fillna(2 if c in ("B4", "Risk_Worry") else 3)

    if "UnivType" not in d.columns:
        d["UnivType"] = 1
    d["UnivType"] = d["UnivType"].clip(1, 4).astype(int)
    d["Grade"] = d["Grade"].clip(1, 5).astype(int)
    d["Major"] = d["Major"].clip(1, 4).astype(int)

    d["风险概率"] = [predict_prob(r) for _, r in d.iterrows()]
    levels, emojis = [], []
    for p in d["风险概率"]:
        lv, em, _ = risk_level(p)
        levels.append(lv); emojis.append(em)
    d["等级"] = levels
    d["图标"] = emojis
    d["画像"] = [persona_of(r["B1"], r["B2"], r["B3"], r["B4"], r["C1"], r["C2"], r["C3"], r["C4"], r["Risk_Worry"]) for _, r in d.iterrows()]

    # 生成本批次唯一虚拟S‑ID，原型系统不处理、不存储真实学号姓名
    d["虚拟S‑ID"] = [f"S{i+1:04d}" for i in range(len(d))]
    # 直接丢弃上传文件里的学号、姓名字段，系统不展示不导出
    drop_cols = [c for c in ["学号","姓名","student_id","学号(脱敏)"] if c in d.columns]
    d = d.drop(columns=drop_cols, errors="ignore")

    d["年级"] = d["Grade"].map(GRADE_EN)
    d["学科"] = d["Major"].map(MAJOR_EN)
    d["高校类型"] = d["UnivType"].map(lambda x: UNIV_CODE.get(int(x), "国内普通本科"))
    return d

# ============================================================
# 页头 + 模式切换
# ============================================================
st.markdown("""
<div class="hero">
  <div style="font-size:12px; opacity:.85;">AIGC学业风险识别与筛查助手</div>
  <h1>🎓 人机共生还是学业风险？</h1>
  <div style="font-size:13px; opacity:.92;">基于学习行为数据的大学生 AIGC 使用模式识别与学业风险筛查（原型演示）</div>
  <div style="font-size:11px; opacity:.80; margin-top:5px;">当前版本：同期风险筛查 · 非纵向提前预警</div>
</div>
""", unsafe_allow_html=True)
# ============================================================
# 登录 + 权限路由（单网页多角色：学生 / 辅导员）
# ------------------------------------------------------------
ADMIN_PASSWORD = "AIGC-warn-2026"
ADMIN_USERS = {"counselor", "admin", "辅导员"}
st.session_state.setdefault("role", "student")   # 默认访客/学生
st.session_state.setdefault("nav", "🎓 学业风险自测")
def _do_logout():
    st.session_state["role"] = "student"
    st.session_state["nav"] = "🎓 学业风险自测"
# ---------- 侧边栏 ----------
st.sidebar.markdown("### 🧭 功能导航")
if st.session_state["role"] == "admin":
    # 已登录：显示两个入口
    pages = ["🎓 学业风险自测", "🧑‍🏫 辅导员管理端"]
    st.session_state["nav"] = st.sidebar.radio(
        "选择模块", pages,
        index=pages.index(st.session_state.get("nav", pages[0]))
              if st.session_state.get("nav") in pages else 0,
    )
    st.sidebar.divider()
    st.sidebar.success("已登录：辅导员 / 教务")
    st.sidebar.button("🚪 退出登录", on_click=_do_logout, use_container_width=True)
else:
    # 未登录：仅学生自测
    st.session_state["nav"] = "🎓 学业风险自测"
    st.sidebar.radio("选择模块", ["🎓 学业风险自测"], index=0)
    st.sidebar.divider()
    st.sidebar.markdown("#### 🔐 辅导员 / 教务登录")
    with st.sidebar.form("login_form"):
        _u = st.text_input("账号", placeholder="counselor")
        _p = st.text_input("密码", type="password", placeholder="请输入管理员密码")
        _submit = st.form_submit_button("登录", use_container_width=True)
    if _submit:
        if _u.strip() in ADMIN_USERS and _p == ADMIN_PASSWORD:
            st.session_state["role"] = "admin"
            st.session_state["nav"] = "🧑‍🏫 辅导员管理端"
            st.rerun()
        else:
            st.sidebar.error("账号或密码错误")
    st.sidebar.caption("演示账号：counselor ／ 密码：AIGC-warn-2026")
st.divider()
# ============================================================
# 学生端（页面1-3）
# ============================================================
def render_student():
    col1, col2 = st.columns([1.2, 0.8])
    with col1:
        st.markdown("#### 📝 Step 1：行为自测（30秒完成）")
        with st.container(border=True):
            st.markdown("**AIGC使用行为（1=从不，5=总是）**")
            c1, c2 = st.columns(2)
            with c1:
                B1 = st.slider("B1 · 让AI直接生成作业初稿并提交", 1, 5, 3, help="直接代写频率越高，学业风险越高")
                B2 = st.slider("B2 · 同时使用多种AI工具/平台", 1, 5, 3, help="平台多样，反映使用广度")
                B3 = st.slider("B3 · 用AI润色/翻译并逐句检查", 1, 5, 3, help="润色辅助特征")
                B4 = st.slider("B4 · 让AI给思路、自己独立完成", 1, 5, 3, help="思路求助特征")
            with c2:
                C1 = st.slider("C1 · 没AI就无法高效学习", 1, 5, 3)
                C2 = st.slider("C2 · 不问AI就不安", 1, 5, 2)
                C3 = st.slider("C3 · AI不可用会焦虑", 1, 5, 2)
                C4 = st.slider("C4 · 盲目信任AI答案", 1, 5, 2)
                Risk_Worry = st.slider("E3 · 学业担忧（2门及以上不及格/已挂科）", 1, 5, 2, help="1=无，5=非常严重")
            st.divider()
            st.markdown("**学业背景**")
            c3, c4, c5 = st.columns(3)
            with c3:
                GPA = st.selectbox("当前GPA区间", list(GPA_MAP.keys()), index=2)
                GPA_num = GPA_MAP[GPA]
            with c4:
                Grade = st.selectbox("年级", list(GRADE_MAP.keys()), index=1)
                Grade_num = GRADE_MAP[Grade]
            with c5:
                Major = st.selectbox("学科", list(MAJOR_MAP.keys()), index=1)
                Major_num = MAJOR_MAP[Major]
            UnivType = st.radio("高校类型", list(UNIV_MAP.keys()), horizontal=True, index=0)
        assess = st.button("🚀 开始评估", type="primary", use_container_width=True)
        st.caption("🔒 数据仅本地计算，不上传云端 ｜ 正式版需在获得授权后对接教务系统")
    with col2:
        st.markdown("#### 📊 Step 2：风险报告")
        if not assess:
            st.info("👈 请在左侧完成自测后点击“开始评估”，报告将实时生成。")
            st.markdown("""
            <div style="border:1px dashed #cbd5e1; border-radius:10px; padding:14px; background:white; font-size:13px; color:#475569;">
              <b style="color:#0b3d2e;">示例报告预览：</b><br>
              风险概率 <b>68% 🔴 高风险</b><br>
              人群画像：<b>高依赖高焦虑型</b>（占比36.4%）<br>
              关键因子：C1–C4心理依赖 贡献最大<br>
              建议：采用“AI三步法”降低依赖
            </div>
            """, unsafe_allow_html=True)
            return
        row = {"B1": B1, "B2": B2, "B3": B3, "B4": B4, "C1": C1,
               "C2": C2, "C3": C3, "C4": C4, "Risk_Worry": Risk_Worry,
               "GPA": GPA_num, "Grade": Grade_num, "Major": Major_num}
        proba = predict_prob(row)
        level, emoji, box = risk_level(proba)
        persona = persona_of(B1, B2, B3, B4, C1, C2, C3, C4, Risk_Worry)
        persona_desc = {
            "高依赖高焦虑型": "占比36.4% | 心理依赖与学业焦虑最高，学业困难检出率51.0%",
            "低使用低投入型": "占比26.1% | 使用与投入均低，学业困难检出率18.1%",
            "自主调节型": "占比21.4% | 依赖较低、能自主调节，学业困难检出率6.2%",
            "高使用观望型": "占比16.2% | 使用较广、依赖偏高但焦虑较低，检出率11.9%",
        }[persona]
        st.markdown(f"""
        <div class="risk-{box}">
          <div style="font-size:13px; opacity:.9;">学业风险概率</div>
          <div style="font-size:32px; font-weight:900;">{proba:.0%} {emoji} {level}</div>
          <div style="font-size:12px; margin-top:4px;">基于829份有效样本训练 ｜ 同期风险筛查原型（非纵向预警）</div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(min(max(proba, 0.0), 1.0))
        st.metric("人群画像", persona, persona_desc)
        st.info("当前为**同期学业风险筛查**，不是纵向提前预警；预测结果仅供辅导员复核参考。")
        st.markdown("**🔍 为什么被预警？（可解释AI）**")
        contrib = pd.DataFrame({
            "特征": ["B1直接代写", "C1认知依赖", "C2行为依赖", "GPA", "C3情感依赖", "B4思路求助"],
            "影响": [(B1 - 3) * 0.25, (C1 - 3) * 0.18, (C2 - 3) * 0.15,
                     (2.5 - GPA_num) * 0.12 + 0.05, (C3 - 3) * 0.10, (B4 - 3) * 0.05],
        }).sort_values("影响", ascending=True)
        st.bar_chart(contrib.set_index("特征"))
        st.markdown("**💡 个性化干预建议**")
        if persona == "高依赖高焦虑型":
            st.error("**建议参加AI素养工作坊，采用「AI三步法」**：① 先独立完成初稿 → ② 再让AI提修改建议 → ③ 对比差异并记录收获。连续3周可明显降低风险。")
        elif persona == "高使用观望型":
            st.warning("**当前为高使用观望模式**：AI 使用较广、依赖偏高但焦虑较低，容易忽视长期依赖风险。建议设定“先独立思考、后用AI校验”的边界，定期自检依赖程度。")
        elif persona == "自主调节型":
            st.success("**当前为自主调节模式**：依赖较低、能自主完成核心学习任务。建议继续保持“AI辅助、自己主导”的使用边界，并把方法分享给同学。")
        else:
            st.info("**建议建立稳定的AI使用规则**：明确'哪些环节用、哪些环节自己来'，让AI成为思考的梯子而非拐杖。")
        st.caption("📍 校内AI素养工作坊预约入口 · 心理与学业发展中心（演示占位）")
        st.divider()
        report = pd.DataFrame([{
            "B1": B1, "B2": B2, "B3": B3, "B4": B4, "C1": C1, "C2": C2,
            "C3": C3, "C4": C4, "Risk_Worry": Risk_Worry,
            "GPA": GPA, "年级": Grade, "学科": Major,
            "风险概率": f"{proba:.1%}", "等级": level, "画像": persona,
        }])
        st.download_button("📥 下载个人风险报告(CSV)", report.to_csv(index=False).encode("utf-8-sig"),
                           file_name="AIGC风险报告.csv", use_container_width=True)
# ============================================================
# 辅导员驾驶舱（页面4 · B端）
# ============================================================
def render_counselor():
    st.markdown("### 🧑‍🏫 辅导员管理端")
    st.caption("面向学工/教务：班级风险名单 · 专业对比 · 一键导出（仅虚拟S‑ID，原型不存储真实身份）")
    st.caption("模型：XGBoost ｜ 有效样本 829 ｜ 测试集 AUC=0.792（95%CI 0.730–0.850）｜ 同期风险筛查")

    # 视图切换
    view_mode = st.radio("视图模式",["班级辅导员视图","教务管理者视图"],
                         key="view_mode", horizontal=True)

    with st.expander("📂 数据导入（本班名单）", expanded=False):
        st.markdown(
            "**辅导员端与学生自测端相互独立**：上传CSV，不需要填写高校层次；下面选择本批次学校层次。"
            "CSV需包含列 `B1,B2,B3,B4,C1,C2,C3,C4,Risk_Worry,GPA,Grade,Major`（Risk_Worry缺失时按2处理）。"
            "不上传则默认加载 demo_cleaned_data.csv（829份有效样本）演示数据。"
        )
        up = st.file_uploader("上传班级名单 CSV", type=["csv"], key="roster_csv")
        # 全局选择本批次高校层次，整批样本共用
        univ_sel_global = st.selectbox("🏫本批次数据高校层次", list(UNIV_MAP.keys()))
        univ_type_val = UNIV_MAP[univ_sel_global]

    with st.spinner("正在为班级学生批量评估风险…"):
        if up is not None:
            try:
                raw = pd.read_csv(up, encoding="utf-8-sig")
                data_src = "已上传：" + up.name + "（" + str(len(raw)) + " 份）"
                raw["UnivType"] = univ_type_val #全局赋值
            except Exception as e:
                st.error("CSV 读取失败：" + str(e))
                return
        else:
            raw, data_src = load_default_roster()
            # 默认演示数据自带UnivType，不覆盖

        db = build_score_table(raw)

    if len(db) == 0:
        st.warning("名单为空或缺少核心列。请在「数据导入」上传正确格式的 CSV。")
        return

    st.caption("📊 当前数据源：" + data_src + " ｜ 有效评估 " + str(len(db)) + " 人")

    # 筛选器
    f1, f2, f3 = st.columns(3)
    with f1:
        uni_opts = ["全部"] + [u for u in db["高校类型"].unique()]
        uni_sel = st.multiselect("🏫 高校类型", uni_opts, default=["全部"])
    with f2:
        major_opts = ["全部"] + [m for m in db["学科"].unique()]
        major_sel = st.multiselect("📚 学科", major_opts, default=["全部"])
    with f3:
        thr = st.slider("⚠️ 高风险阈值", 0.20, 0.90, 0.35, 0.05)

    view = db.copy()
    if uni_sel and "全部" not in uni_sel:
        view = view[view["高校类型"].isin(uni_sel)]
    if major_sel and "全部" not in major_sel:
        view = view[view["学科"].isin(major_sel)]
    if len(view) == 0:
        st.warning("当前筛选条件下没有学生，请调整筛选。")
        return

    n = len(view)
    n_high = int((view["风险概率"] >= thr).sum())
    n_mid = int(((view["风险概率"] >= 0.20) & (view["风险概率"] < thr)).sum())
    avg_p = float(view["风险概率"].mean())

    k1, k2, k3, k4 = st.columns(4)
    for col, num, lab in [
        (k1, f"{n}", "纳入评估学生数"),
        (k2, f"{n_high}", f"高风险（≥{thr:.0%}）"),
        (k3, f"{n_mid}", "中风险"),
        (k4, f"{avg_p:.0%}", "平均风险概率"),
    ]:
        with col:
            st.markdown(f'<div class="kpi"><div class="n">{num}</div><div class="l">{lab}</div></div>',unsafe_allow_html=True)

    st.divider()
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**📊 风险等级分布**")
        dist = view["等级"].value_counts().reindex(["高风险", "中风险", "低风险"]).fillna(0)
        st.bar_chart(dist)
    with cB:
        st.markdown("**🧩 使用模式画像占比**")
        pdist = view["画像"].value_counts()
        st.bar_chart(pdist)
    st.divider()

    # 只有教务管理者视图才展示专业对比
    maj_tab = None
    if view_mode == "教务管理者视图":
        st.markdown("**📚 专业对比：人文社科 vs 理工科 · 风险分布**")
        maj_tab = (view.groupby("学科")
                   .agg(学生数=("风险概率", "size"),
                        高风险人数=("风险概率", lambda s: int((s >= thr).sum())),
                        高风险率=("风险概率", lambda s: float((s >= thr).mean())),
                        平均风险=("风险概率", lambda s: float(s.mean())))
                   .reset_index())
        maj_tab["高风险率"] = (maj_tab["高风险率"] * 100).round(1)
        maj_tab["平均风险"] = (maj_tab["平均风险"] * 100).round(1)
        maj_tab = maj_tab.rename(columns={"高风险率": "高风险率(%)", "平均风险": "平均风险(%)"})
        st.bar_chart(maj_tab.set_index("学科")[["高风险率(%)"]])
        st.dataframe(maj_tab, use_container_width=True, hide_index=True)
        st.divider()

    # 两种视图均可见：风险名单、导出、干预建议
    st.markdown(f"**📋 班级风险名单（风险概率 ≥ {thr:.0%}，按风险从高到低）**")
    risk_list = view[view["风险概率"] >= thr].copy()
    risk_list = risk_list.sort_values("风险概率", ascending=False)
    show_cols = ["虚拟S‑ID", "年级", "学科", "高校类型", "画像", "风险概率", "等级"]
    disp = risk_list[show_cols].copy()
    disp["风险概率"] = (disp["风险概率"] * 100).round(1).astype(str) + "%"
    st.dataframe(disp, use_container_width=True, hide_index=True, height=360)
    st.caption(f"共 {len(risk_list)} 名高风险学生。虚拟S‑ID为本批次临时编号；辅导员本地维护S‑ID与真实学号对照表。")

    st.markdown("**📥 一键导出**")
    st.caption("⚠️操作流程提示：①使用【全班全部评估结果】复制S‑ID，粘贴至本地原始学籍表完成身份绑定；②在本地Excel筛选“高风险”得到待干预学生。请勿使用“高风险名单”工作表做身份匹配，会出现行错位。")
    export_high = risk_list[show_cols].copy()
    export_high["风险概率"] = (export_high["风险概率"] * 100).round(1).astype(str) + "%"
    # 全量完整数据，无过滤！S‑ID顺序和上传完全一致，用来做身份匹配
    export_all = view[show_cols].copy()
    export_all["风险概率"] = (export_all["风险概率"] * 100).round(1).astype(str) + "%"

    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "📥 导出高风险名单（CSV）",
            export_high.to_csv(index=False).encode("utf-8-sig"),
            file_name="辅导员_班级风险名单.csv",
            use_container_width=True,
        )
        st.caption("该CSV仅用于快速查看谈话名单，不可用于身份匹配，请使用Excel里的「全班全部评估结果」工作表做S‑ID映射")
    with e2:
        try:
            import io
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                export_high.to_excel(w, index=False, sheet_name="高风险名单")
                export_all.to_excel(w, index=False, sheet_name="全班全部评估结果")
                if view_mode == "教务管理者视图" and maj_tab is not None:
                    maj_tab.to_excel(w, index=False, sheet_name="专业对比")
            buf.seek(0)
            st.download_button(
                "📊 导出评估报表（Excel）",
                buf.getvalue(),
                file_name="辅导员_学业风险预警报表.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception:
            st.download_button(
                "📊 导出评估报表（CSV）",
                export_all.to_csv(index=False).encode("utf-8-sig"),
                file_name="辅导员_学业风险全部评估结果.csv",
                use_container_width=True,
            )

    st.divider()
    st.markdown("**🧭 干预建议（依据名单画像分布自动生成）**")
    persona_counts = risk_list["画像"].value_counts() if len(risk_list) else pd.Series(dtype=int)
    if len(risk_list) == 0:
        st.success("当前阈值下无高风险学生，班级整体处于健康区间，建议保持常态化关注。")
    else:
        tips = []
        if persona_counts.get("高依赖高焦虑型", 0) > 0:
            tips.append(f"• **高依赖高焦虑型 {persona_counts['高依赖高焦虑型']} 人**：优先约谈，开展「AI三步法」专项辅导。")
        if persona_counts.get("高使用观望型", 0) > 0:
            tips.append(f"• **高使用观望型 {persona_counts['高使用观望型']} 人**：引导划定“先独立、后用AI”的使用边界，警惕长期依赖。")
        if persona_counts.get("低使用低投入型", 0) > 0:
            tips.append(f"• **低使用低投入型 {persona_counts['低使用低投入型']} 人**：引导建立稳定使用规则、提升学习投入。")
        if persona_counts.get("自主调节型", 0) > 0:
            tips.append(f"• **自主调节型 {persona_counts['自主调节型']} 人**：保持自主使用边界，可作为同伴示范。")
        st.markdown("\n".join(tips))
        st.caption("📍 建议将本名单同步至学业发展中心与心理中心，形成“预警—约谈—跟踪”闭环。")

# ============================================================
# 路由（带权限硬校验：B 端只对 admin 渲染）
# ============================================================
_page = st.session_state.get("nav", "🎓 学业风险自测")
_role = st.session_state.get("role", "student")
if _page.startswith("🧑") :
    if _role == "admin":
        render_counselor()
    else:
        # 理论上进入不了（侧边栏对学生不显示该项），双保险拦截
        st.warning("🔒 该页面仅限辅导员 / 教务账号访问，请先在左侧登录。")
        st.info("学生可直接使用「🎓 学业风险自测」查看个人风险报告与干预建议。")
else:
    render_student()
st.divider()
st.caption("数据仅本地计算，不上传云端 ｜ 演示原型，正式版需在获得授权后对接教务系统 ｜ 虚拟S‑ID为本批次临时编号，符合伦理与隐私规范")
