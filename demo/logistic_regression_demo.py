# ==============================================
# Sklearn 逻辑回归完整实现（预测用户逾期还款）
# 可直接在 Anaconda 中运行
# ==============================================

# 1. 导入所有所需模块
# （1）. 数据处理模块
import numpy as np  # 处理数值型数组（特征矩阵、标签数组）
import pandas as pd  # 读取和处理表格数据（如CSV）
# （2）. 模型核心模块
from sklearn.linear_model import LogisticRegression  # 逻辑回归模型
# （3）. 数据预处理模块
from sklearn.preprocessing import StandardScaler  # 特征标准化（逻辑回归必需）
from sklearn.model_selection import train_test_split  # 拆分训练集/测试集
# （4）. 模型评估模块
from sklearn.metrics import (
    accuracy_score,  # 准确率（基础指标）
    confusion_matrix,  # 混淆矩阵（看正负类预测细节）
    classification_report,  # 综合指标（精确率、召回率、F1）
    precision_score,  # 精确率
    recall_score,  # 召回率
    f1_score,  # F1分数
    roc_auc_score,  # AUC值（不平衡数据核心指标）
    roc_curve  # 绘制ROC曲线
)
# （5）. 可视化模块
import matplotlib.pyplot as plt

# 设置中文显示（避免图表中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统用这个
# plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac系统用这个
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 2. 准备数据（使用模拟数据，无需额外文件，直接运行）
np.random.seed(42)  # 固定随机种子，结果可复现
n_samples = 1000

# 生成4个特征
age = np.random.normal(loc=35, scale=8, size=n_samples)  # 年龄
monthly_income = np.random.normal(loc=8000, scale=3000, size=n_samples)  # 月收入
credit_limit = np.random.normal(loc=50000, scale=20000, size=n_samples)  # 信用卡额度
overdue_history = np.random.randint(low=0, high=5, size=n_samples)  # 历史逾期次数

# 生成标签（0=不逾期，1=逾期）
overdue_prob = 1 / (1 + np.exp(-(0.3*overdue_history - 0.0001*monthly_income + 0.00005*credit_limit - 0.0001*age)))
y = np.random.binomial(n=1, p=overdue_prob, size=n_samples)

# 组合为DataFrame
X = pd.DataFrame({
    'age': age,
    'monthly_income': monthly_income,
    'credit_limit': credit_limit,
    'overdue_history': overdue_history
})

# 打印数据基本信息
print("="*50)
print("数据基本信息")
print("="*50)
print(f"数据形状（样本数，特征数）：{X.shape}")
print("\n前5行数据：")
print(X.head())
print("\n标签分布（逾期样本占比）：")
print(pd.Series(y).value_counts(normalize=True).round(3))

# 3. 拆分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # 保持标签分布一致
)

print("\n" + "="*50)
print("数据拆分结果")
print("="*50)
print(f"训练集特征形状：{X_train.shape}")
print(f"测试集特征形状：{X_test.shape}")
print(f"训练集标签分布：\n{pd.Series(y_train).value_counts(normalize=True).round(3)}")
print(f"测试集标签分布：\n{pd.Series(y_test).value_counts(normalize=True).round(3)}")

# 4. 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 训练集：拟合+转换
X_test_scaled = scaler.transform(X_test)  # 测试集：仅转换

print("\n" + "="*50)
print("标准化结果验证")
print("="*50)
print(f"标准化后训练集特征均值（应接近0）：{np.round(X_train_scaled.mean(axis=0), 3)}")
print(f"标准化后训练集特征方差（应接近1）：{np.round(X_train_scaled.var(axis=0), 3)}")

# 5. 初始化并训练逻辑回归模型
model = LogisticRegression(
    penalty='l2',
    C=1.0,
    solver='liblinear',
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)
model.fit(X_train_scaled, y_train)

print("\n" + "="*50)
print("模型训练结果（特征系数）")
print("="*50)
coef_df = pd.DataFrame({
    'feature': X.columns,
    'coefficient': model.coef_[0]
})
print(coef_df)
print(f"\n模型截距（b）：{model.intercept_[0]:.3f}")
print("\n系数解读：正数→特征值越大，逾期概率越高；负数→特征值越大，逾期概率越低")

# 6. 模型预测
y_pred = model.predict(X_test_scaled)  # 预测标签
y_pred_proba = model.predict_proba(X_test_scaled)  # 预测概率
y_pred_proba_positive = y_pred_proba[:, 1]  # 正类（逾期）概率

print("\n" + "="*50)
print("预测结果示例")
print("="*50)
print(f"前10个测试样本预测标签：{y_pred[:10]}")
print("\n前10个测试样本预测概率（不逾期，逾期）：")
print(np.round(y_pred_proba[:10], 3))

# 7. 模型评估
print("\n" + "="*50)
print("模型评估结果")
print("="*50)

# 7.1 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    columns=['预测不逾期（0）', '预测逾期（1）'],
    index=['实际不逾期（0）', '实际逾期（1）']
)
print("混淆矩阵：")
print(cm_df)

# 7.2 综合分类报告
print("\n分类报告：")
print(classification_report(
    y_test, y_pred,
    target_names=['不逾期（0）', '逾期（1）'],
    digits=3
))

# 7.3 核心指标汇总
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, y_pred_proba_positive)

print("\n核心指标汇总：")
print(f"准确率：{accuracy:.3f}")
print(f"精确率：{precision:.3f}")
print(f"召回率：{recall:.3f}")
print(f"F1分数：{f1:.3f}")
print(f"AUC值：{auc_score:.3f}")

# 7.4 绘制ROC曲线（自动弹出图表）
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba_positive)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='red', lw=2, label=f'ROC曲线 (AUC = {auc_score:.3f})')
plt.plot([0, 1], [0, 1], color='blue', lw=2, linestyle='--', label='随机猜测（AUC=0.5）')
plt.xlabel('假阳性率（FPR）')
plt.ylabel('真阳性率（TPR）')
plt.title('逻辑回归ROC曲线')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.show()  # 弹出图表窗口

print("\n" + "="*50)
print("程序运行结束！ROC曲线已弹出")
print("="*50)